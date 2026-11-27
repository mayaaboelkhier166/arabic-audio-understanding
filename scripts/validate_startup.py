"""
Startup validation script.

Run this before starting the application to ensure the environment is ready.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from src.utils.environment import validate_environment
from src.utils.config_validator import validate_all_configs


def main():
    parser = argparse.ArgumentParser(description="Validate startup environment")
    parser.add_argument(
        "--strict", action="store_true", help="Exit with error if validation fails"
    )
    parser.add_argument(
        "--output", type=str, help="Save validation results to JSON file"
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    print("\n" + "=" * 60)
    print("ARABIC AUDIO UNDERSTANDING SYSTEM - STARTUP VALIDATION")
    print("=" * 60)

    # Environment validation
    print("\n🔍 Validating Environment...")
    env_results = validate_environment(strict=args.strict)
    print(f"   Status: {env_results['status'].upper()}")

    if env_results["errors"]:
        print("   ❌ Errors:")
        for err in env_results["errors"]:
            print(f"      • {err}")

    # Config validation
    print("\n🔍 Validating Configuration...")
    try:
        config_results = validate_all_configs(strict=args.strict)
        print(f"   Status: {config_results['status'].upper()}")

        if config_results["errors"]:
            print("   ❌ Errors:")
            for err in config_results["errors"]:
                print(f"      • {err}")
    except Exception as e:
        config_results = {"status": "failed", "errors": [str(e)]}
        print(f"   ❌ Status: FAILED - {e}")
        if args.strict:
            sys.exit(1)

    # Combined results
    all_results = {
        "environment": env_results,
        "configuration": config_results,
        "overall_status": "healthy" if env_results["status"] == "healthy" and config_results["status"] == "valid" else "unhealthy",
    }

    # Save to file if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {output_path}")

    # Final status
    print("\n" + "=" * 60)
    if all_results["overall_status"] == "healthy":
        print("✅ STARTUP VALIDATION PASSED - System is ready to run")
        print("=" * 60)
        sys.exit(0)
    else:
        print("❌ STARTUP VALIDATION FAILED - Fix errors before starting")
        print("=" * 60)
        if args.strict:
            sys.exit(1)
        else:
            sys.exit(0)


if __name__ == "__main__":
    main()
