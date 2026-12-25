import argparse
import json
from .policy import PROFILES, cgroup_memory
from .model import HeadConfig, SpecializedHeads


def main():
    parser = argparse.ArgumentParser(description="ZUIM experimental reference tools")
    parser.add_argument("command", choices=["status", "memory"])
    args = parser.parse_args()
    if args.command == "memory":
        print(json.dumps({"scope": "current cgroup, not isolated model benchmark", **cgroup_memory()}, indent=2))
    else:
        print(json.dumps({"status": "experimental_unqualified", "foundation_candidate": "Qwen/Qwen3.5-0.8B-Base",
                          "head_parameters": SpecializedHeads(HeadConfig()).parameter_count(),
                          "profiles": {k: vars(v) for k,v in PROFILES.items()},
                          "trained_weights": False, "production_enabled": False}, indent=2))
