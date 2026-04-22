"""
Full Pipeline Orchestrator
Runs: SFT → Reward Model → DPO → Evaluation

Usage:
    python pipeline.py                    # Run all stages
    python pipeline.py --stage sft        # Run only SFT
    python pipeline.py --stage reward     # Run only Reward Model
    python pipeline.py --stage dpo        # Run only DPO
    python pipeline.py --stage eval       # Run only Evaluation
    python pipeline.py --stage serve      # Launch API server
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime


STAGES = ["sft", "reward", "dpo", "eval", "serve"]

STAGE_DESCRIPTIONS = {
    "sft": "Supervised Fine-Tuning on domain-specific instruction data",
    "reward": "Reward Model training on human preference pairs",
    "dpo": "DPO alignment (RLHF without PPO)",
    "eval": "Evaluation: Base vs SFT vs DPO comparison",
    "serve": "FastAPI inference server",
}


def log(msg: str, stage: str = "PIPELINE"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}][{stage}] {msg}")


def run_stage(stage: str):
    log(f"Starting: {STAGE_DESCRIPTIONS[stage]}", stage.upper())

    scripts = {
        "sft": "python train/sft_train.py",
        "reward": "python train/reward_model_train.py",
        "dpo": "python train/dpo_train.py",
        "eval": "python eval/evaluate.py",
        "serve": "python serve/serve.py",
    }

    cmd = scripts[stage]
    log(f"Running: {cmd}", stage.upper())

    result = subprocess.run(cmd, shell=True, text=True)
    if result.returncode != 0:
        log(f"Stage failed with code {result.returncode}", stage.upper())
        sys.exit(result.returncode)

    log(f"Stage complete ✓", stage.upper())


def run_pipeline(stages: list):
    log("=" * 60)
    log("LLM + RLHF Pipeline")
    log(f"Stages to run: {' → '.join(stages)}")
    log("=" * 60)

    os.makedirs("outputs", exist_ok=True)

    pipeline_log = {
        "started_at": datetime.now().isoformat(),
        "stages": stages,
        "results": {},
    }

    for stage in stages:
        start = datetime.now()
        try:
            run_stage(stage)
            pipeline_log["results"][stage] = {
                "status": "success",
                "duration_seconds": (datetime.now() - start).total_seconds(),
            }
        except SystemExit as e:
            pipeline_log["results"][stage] = {"status": "failed"}
            pipeline_log["failed_at"] = stage
            with open("outputs/pipeline_log.json", "w") as f:
                json.dump(pipeline_log, f, indent=2)
            sys.exit(1)

    pipeline_log["completed_at"] = datetime.now().isoformat()

    with open("outputs/pipeline_log.json", "w") as f:
        json.dump(pipeline_log, f, indent=2)

    log("=" * 60)
    log("All stages completed successfully! ✓")
    log("=" * 60)
    log("Next steps:")
    log("  1. Run: python pipeline.py --stage serve")
    log("  2. Open dashboard: open dashboard/index.html")
    log("  3. Check results: outputs/eval_results/eval_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM RLHF Pipeline Orchestrator")
    parser.add_argument(
        "--stage",
        choices=STAGES + ["all"],
        default="all",
        help="Which stage to run (default: all)",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        help="Resume pipeline from a specific stage",
    )
    args = parser.parse_args()

    if args.from_stage:
        idx = STAGES.index(args.from_stage)
        stages_to_run = STAGES[idx:-1]  # Exclude 'serve'
    elif args.stage == "all":
        stages_to_run = STAGES[:-1]  # Exclude 'serve' from default run
    else:
        stages_to_run = [args.stage]

    run_pipeline(stages_to_run)
