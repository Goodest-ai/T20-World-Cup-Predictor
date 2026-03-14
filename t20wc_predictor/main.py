"""CLI entry point for the T20 World Cup Win Probability Prediction System.

Commands:
    download  - Download Cricsheet T20I historical data
    process   - Parse JSON files and build feature tables
    train     - Train the prediction model pipeline
    backtest  - Run walk-forward backtesting on past T20 World Cups
    predict   - Predict win probability for a specific match
    semis     - Predict the upcoming T20 WC 2026 semi-finals
    live      - Start live polling for an active match
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from t20wc_predictor.config.settings import Settings
from t20wc_predictor.config.tournament import SEMI_FINALS, FINAL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def cmd_download(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.ingestion.cricsheet import download_t20i_data
    settings.paths.ensure_dirs()
    output = download_t20i_data(settings.paths.raw_data_dir)
    print(f"Data downloaded to {output}")


def cmd_process(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.ingestion.cricsheet import (
        build_ball_by_ball_dataset,
        build_match_dataset,
    )

    settings.paths.ensure_dirs()
    raw = settings.paths.raw_data_dir
    proc = settings.paths.processed_data_dir

    print("Building match dataset...")
    matches = build_match_dataset(raw, proc / "matches.parquet")
    print(f"  {len(matches)} matches processed")

    wc = matches[matches["is_world_cup"]]
    print(f"  {len(wc)} T20 World Cup matches found")

    print("Building ball-by-ball dataset...")
    balls = build_ball_by_ball_dataset(raw, proc / "ball_by_ball.parquet")
    print(f"  {len(balls)} deliveries processed")

    print(f"\nAll datasets saved to {proc}")


def cmd_train(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.features.pipeline import FEATURE_COLUMNS, TARGET_COLUMN, FeaturePipeline
    from t20wc_predictor.models.adjustment import PostTossAdjustment
    from t20wc_predictor.models.baseline import BaselineModel
    from t20wc_predictor.models.calibration import ProbabilityCalibrator

    settings.paths.ensure_dirs()
    proc = settings.paths.processed_data_dir
    model_dir = settings.paths.model_dir

    print("Loading datasets...")
    matches = pd.read_parquet(proc / "matches.parquet")
    balls = pd.read_parquet(proc / "ball_by_ball.parquet")

    print("Building feature matrix (this may take a while)...")
    pipeline = FeaturePipeline(settings)
    features = pipeline.build_training_features(matches, balls)

    features.to_parquet(proc / "features.parquet", index=False)
    print(f"Feature matrix: {features.shape}")

    val_size = max(30, int(len(features) * 0.15))
    X_train = features[FEATURE_COLUMNS].iloc[:-val_size]
    y_train = features[TARGET_COLUMN].iloc[:-val_size]
    X_val = features[FEATURE_COLUMNS].iloc[-val_size:]
    y_val = features[TARGET_COLUMN].iloc[-val_size:]

    print("Training LightGBM baseline model...")
    baseline = BaselineModel(settings.lgbm)
    baseline.train(X_train, y_train, eval_set=(X_val, y_val))
    baseline.save(model_dir / "baseline_model.joblib")

    importance = baseline.feature_importance()
    print("\nTop 10 features by importance:")
    print(importance.head(10).to_string(index=False))

    print("\nTraining post-toss adjustment model...")
    train_preds = baseline.predict_proba(features[FEATURE_COLUMNS])
    adjustment = PostTossAdjustment()

    toss_signals = (features["venue_toss_field_win_pct"] - 0.5).values
    xi_signals = np.zeros(len(features))
    pitch_signals = np.zeros(len(features))
    weather_signals = features["dew_factor"].values
    tournament_form_signals = np.zeros(len(features))

    adj_result = adjustment.fit(
        baselines=train_preds,
        toss_signals=toss_signals,
        xi_signals=xi_signals,
        pitch_signals=pitch_signals,
        weather_signals=weather_signals,
        tournament_form_signals=tournament_form_signals,
        outcomes=features[TARGET_COLUMN].values,
    )
    adjustment.save(model_dir / "adjustment.joblib")
    print(f"Adjustment coefficients: {adj_result['coefficients']}")

    print("Fitting probability calibrator...")
    val_preds = baseline.predict_proba(X_val)
    calibrator = ProbabilityCalibrator()
    calibrator.fit(val_preds, y_val.values)
    calibrator.save(model_dir / "calibrator.joblib")

    print(f"\nAll models saved to {model_dir}")


def cmd_backtest(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.backtesting.engine import WalkForwardBacktester

    proc = settings.paths.processed_data_dir

    print("Loading datasets...")
    matches = pd.read_parquet(proc / "matches.parquet")
    balls = pd.read_parquet(proc / "ball_by_ball.parquet")

    tournaments = args.tournaments.split(",") if args.tournaments else ["2021", "2022", "2024"]

    print(f"Running walk-forward backtest on T20 World Cups: {tournaments}")
    backtester = WalkForwardBacktester(settings)
    results = backtester.run(matches, balls, test_tournaments=tournaments)

    output_path = proc / "backtest_results.parquet"
    results.to_parquet(output_path, index=False)
    print(f"\nResults saved to {output_path}")


def cmd_predict(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.features.pipeline import FEATURE_COLUMNS, FeaturePipeline
    from t20wc_predictor.models.adjustment import PostTossAdjustment
    from t20wc_predictor.models.baseline import BaselineModel
    from t20wc_predictor.models.calibration import ProbabilityCalibrator

    proc = settings.paths.processed_data_dir
    model_dir = settings.paths.model_dir

    baseline = BaselineModel()
    baseline.load(model_dir / "baseline_model.joblib")
    adjustment = PostTossAdjustment()
    adjustment.load(model_dir / "adjustment.joblib")
    calibrator = ProbabilityCalibrator()
    calibrator.load(model_dir / "calibrator.joblib")

    matches = pd.read_parquet(proc / "matches.parquet")
    balls = pd.read_parquet(proc / "ball_by_ball.parquet")

    pipeline = FeaturePipeline(settings)
    pipeline.build_training_features(matches, balls)

    features = pipeline.build_single_match_features(
        team_a=args.team_a,
        team_b=args.team_b,
        venue=args.venue,
        date=args.date or str(pd.Timestamp.now().date()),
        matches_df=matches,
        ball_df=balls,
        stage=args.stage or "semi_final",
    )

    p_baseline = baseline.predict_single(features)

    print(f"\n{'='*55}")
    print(f"  {args.team_a} vs {args.team_b}")
    print(f"  Venue: {args.venue} | Stage: {args.stage or 'semi_final'}")
    print(f"{'='*55}")
    print(f"\n  Pre-toss probability:")
    print(f"    {args.team_a}: {p_baseline:.1%}")
    print(f"    {args.team_b}: {1 - p_baseline:.1%}")

    if args.toss_winner and args.toss_decision:
        toss_sig = adjustment.compute_toss_signal(
            toss_winner=args.toss_winner,
            toss_decision=args.toss_decision,
            team_1=args.team_a,
            venue_toss_field_win_pct=features.get("venue_toss_field_win_pct", 0.5),
        )
        team_a_bats_first = (
            (args.toss_winner == args.team_a and args.toss_decision == "bat")
            or (args.toss_winner != args.team_a and args.toss_decision == "field")
        )
        weather_sig = adjustment.compute_weather_signal(
            dew_factor=features.get("dew_factor", 0.0),
            team_1_bats_first=team_a_bats_first,
        )

        p_adjusted = adjustment.adjust(
            p_baseline, toss_signal=toss_sig, weather_signal=weather_sig
        )
        p_calibrated = calibrator.calibrate_single(p_adjusted)

        print(f"\n  Post-toss (toss: {args.toss_winner} chose to {args.toss_decision}):")
        print(f"    {args.team_a}: {p_calibrated:.1%}")
        print(f"    {args.team_b}: {1 - p_calibrated:.1%}")

    print()


def cmd_semis(args: argparse.Namespace, settings: Settings) -> None:
    """Predict the T20 World Cup 2026 semi-finals."""
    from t20wc_predictor.features.pipeline import FeaturePipeline
    from t20wc_predictor.models.baseline import BaselineModel

    proc = settings.paths.processed_data_dir
    model_dir = settings.paths.model_dir

    baseline = BaselineModel()
    baseline.load(model_dir / "baseline_model.joblib")

    matches = pd.read_parquet(proc / "matches.parquet")
    balls = pd.read_parquet(proc / "ball_by_ball.parquet")

    pipeline = FeaturePipeline(settings)
    pipeline.build_training_features(matches, balls)

    print("\n" + "=" * 60)
    print("  T20 WORLD CUP 2026 - SEMI-FINAL PREDICTIONS")
    print("=" * 60)

    for sf in SEMI_FINALS:
        features = pipeline.build_single_match_features(
            team_a=sf["team_1"],
            team_b=sf["team_2"],
            venue=sf["venue"],
            date=sf["date"],
            matches_df=matches,
            ball_df=balls,
            stage="semi_final",
        )

        p = baseline.predict_single(features)

        print(f"\n  {sf['match']} | {sf['date']} | {sf['venue']}, {sf['city']}")
        print(f"  {'─'*50}")
        print(f"    {sf['team_1']:<25} {p:.1%}")
        print(f"    {sf['team_2']:<25} {1-p:.1%}")

    print(f"\n{'='*60}\n")


def cmd_odds(args: argparse.Namespace, settings: Settings) -> None:
    """Compare model probabilities against bookmaker odds."""
    from t20wc_predictor.features.pipeline import FeaturePipeline
    from t20wc_predictor.models.baseline import BaselineModel
    from t20wc_predictor.odds import format_match_report

    proc = settings.paths.processed_data_dir
    model_dir = settings.paths.model_dir

    baseline = BaselineModel()
    baseline.load(model_dir / "baseline_model.joblib")

    matches = pd.read_parquet(proc / "matches.parquet")
    balls = pd.read_parquet(proc / "ball_by_ball.parquet")

    pipeline = FeaturePipeline(settings)
    pipeline.build_training_features(matches, balls)

    bankroll = args.bankroll if args.bankroll else None
    kelly_mult = args.kelly_fraction

    if args.semis:
        # Semi-finals shortcut mode
        odds_pairs = []
        if args.odds_sf1:
            odds_pairs.append(args.odds_sf1)
        else:
            print("Error: --odds-sf1 required with --semis")
            sys.exit(1)
        if args.odds_sf2:
            odds_pairs.append(args.odds_sf2)
        else:
            print("Error: --odds-sf2 required with --semis")
            sys.exit(1)

        for i, sf in enumerate(SEMI_FINALS):
            features = pipeline.build_single_match_features(
                team_a=sf["team_1"],
                team_b=sf["team_2"],
                venue=sf["venue"],
                date=sf["date"],
                matches_df=matches,
                ball_df=balls,
                stage="semi_final",
            )
            p = baseline.predict_single(features)

            label = f"{sf['match']} | {sf['date']} | {sf['venue']}, {sf['city']}"
            report = format_match_report(
                team_a=sf["team_1"],
                team_b=sf["team_2"],
                model_prob_a=p,
                odds_a=odds_pairs[i][0],
                odds_b=odds_pairs[i][1],
                match_label=label,
                bankroll=bankroll,
                kelly_multiplier=kelly_mult,
            )
            print(report)
    else:
        # Single match mode
        if not all([args.team_a, args.team_b, args.odds_a, args.odds_b]):
            print("Error: --team-a, --team-b, --odds-a, --odds-b are all required")
            sys.exit(1)

        features = pipeline.build_single_match_features(
            team_a=args.team_a,
            team_b=args.team_b,
            venue=args.venue or "Eden Gardens",
            date=args.date or str(pd.Timestamp.now().date()),
            matches_df=matches,
            ball_df=balls,
            stage=args.stage or "semi_final",
        )
        p = baseline.predict_single(features)

        label = ""
        if args.venue:
            label = f"{args.venue}"
            if args.stage:
                label += f" | {args.stage}"

        report = format_match_report(
            team_a=args.team_a,
            team_b=args.team_b,
            model_prob_a=p,
            odds_a=args.odds_a,
            odds_b=args.odds_b,
            match_label=label,
            bankroll=bankroll,
            kelly_multiplier=kelly_mult,
        )
        print(report)


def cmd_live(args: argparse.Namespace, settings: Settings) -> None:
    from t20wc_predictor.ingestion.live_feed import fetch_pre_match_data

    async def _run():
        print(f"Fetching pre-match data for match {args.match_id}...")
        data = await fetch_pre_match_data(args.match_id, settings.api)

        print(f"\nMatch info retrieved:")
        if data["toss"]:
            print(f"  Toss: {data['toss']['toss_winner']} chose to {data['toss']['toss_decision']}")
        if data["playing_xi"]:
            for team, players in data["playing_xi"].items():
                print(f"\n  {team} XI:")
                for p in players:
                    print(f"    - {p}")
        if data["weather"]:
            w = data["weather"]
            print(f"\n  Weather: {w['description']}, {w['temperature']}C, "
                  f"Humidity: {w['humidity']}%, Wind: {w['wind_speed']}m/s")

    asyncio.run(_run())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T20 World Cup Win Probability Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("download", help="Download Cricsheet T20I data")
    subparsers.add_parser("process", help="Parse JSON files into Parquet datasets")
    subparsers.add_parser("train", help="Train the prediction model pipeline")

    bt = subparsers.add_parser("backtest", help="Run walk-forward backtesting")
    bt.add_argument("--tournaments", default="2021,2022,2024",
                     help="Comma-separated T20 World Cup years to test")

    pred = subparsers.add_parser("predict", help="Predict match win probability")
    pred.add_argument("--team-a", required=True)
    pred.add_argument("--team-b", required=True)
    pred.add_argument("--venue", required=True)
    pred.add_argument("--date", default=None)
    pred.add_argument("--stage", default="semi_final",
                      choices=["group", "super_8", "semi_final", "final"])
    pred.add_argument("--toss-winner", default=None)
    pred.add_argument("--toss-decision", default=None, choices=["bat", "field"])

    subparsers.add_parser("semis", help="Predict T20 WC 2026 semi-finals")

    odds = subparsers.add_parser("odds", help="Compare model probabilities against bookmaker odds")
    odds.add_argument("--team-a", default=None, help="Team A name")
    odds.add_argument("--team-b", default=None, help="Team B name")
    odds.add_argument("--odds-a", type=float, default=None, help="Decimal odds for team A")
    odds.add_argument("--odds-b", type=float, default=None, help="Decimal odds for team B")
    odds.add_argument("--venue", default=None, help="Match venue")
    odds.add_argument("--date", default=None, help="Match date (YYYY-MM-DD)")
    odds.add_argument("--stage", default="semi_final",
                       choices=["group", "super_8", "semi_final", "final"])
    odds.add_argument("--semis", action="store_true",
                       help="Analyze both semi-finals at once")
    odds.add_argument("--odds-sf1", nargs=2, type=float, metavar=("T1", "T2"),
                       help="Decimal odds for SF1 (team1 team2)")
    odds.add_argument("--odds-sf2", nargs=2, type=float, metavar=("T1", "T2"),
                       help="Decimal odds for SF2 (team1 team2)")
    odds.add_argument("--kelly-fraction", type=float, default=0.25,
                       help="Kelly multiplier (default: 0.25 = quarter-Kelly)")
    odds.add_argument("--bankroll", type=float, default=None,
                       help="Bankroll amount for concrete stake sizing")

    live = subparsers.add_parser("live", help="Fetch live match data")
    live.add_argument("--match-id", required=True)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    settings = Settings()

    commands = {
        "download": cmd_download,
        "process": cmd_process,
        "train": cmd_train,
        "backtest": cmd_backtest,
        "predict": cmd_predict,
        "semis": cmd_semis,
        "odds": cmd_odds,
        "live": cmd_live,
    }

    commands[args.command](args, settings)


if __name__ == "__main__":
    main()
