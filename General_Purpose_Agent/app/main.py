"""Entrypoint: reads tasks, routes each through the local model first and
only escalates to Fireworks when the local answer fails a cheap validity
check. Always writes /output/results.json with a best-effort answer for
every task, even if something along the way errors out.
"""
import json
import os
import sys
import traceback
from pathlib import Path

import classify
import local_model
import fireworks_client
import validators as V
from prompts import build_local_prompt, build_fireworks_prompt

OUTPUT_PATH = os.environ.get("RESULTS_OUTPUT_PATH", "/output/results.json")


def find_input_path() -> str:
    env_path = os.environ.get("TASKS_INPUT_PATH")
    candidates = [env_path] if env_path else []
    candidates += ["/input/tasks.json", "/input/input.json", "/data/tasks.json", "/data/input.json"]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    local_fallback = Path(__file__).resolve().parent.parent / "sample_input" / "tasks.json"
    if local_fallback.is_file():
        print(f"[warn] no harness input found, using local fallback: {local_fallback}", file=sys.stderr)
        return str(local_fallback)
    raise FileNotFoundError(
        "No input tasks file found (checked TASKS_INPUT_PATH, /input/tasks.json, "
        "/input/input.json, /data/tasks.json, /data/input.json, and local sample_input/)"
    )


def process_task(task: dict) -> dict:
    task_id = task["task_id"]
    prompt = task["prompt"]
    category = classify.classify(prompt)
    used_fireworks = False

    try:
        sys_p, user_p, opts = build_local_prompt(category, prompt)
        answer = local_model.generate(user_p, system=sys_p, **opts)

        if category == "math":
            # Small coder models sometimes write correct arithmetic but then
            # hallucinate a fake printed result - run the code for real.
            answer = V.verify_math_answer(answer)

        validator = V.VALIDATORS[category]
        needs_escalation = not validator(answer, prompt)

        if category in ("math", "logic") and not needs_escalation:
            # Self-consistency check: a second free local sample at a
            # different temperature. Disagreement -> low confidence.
            second = local_model.generate(
                user_p, system=sys_p, temperature=0.7, max_tokens=opts["max_tokens"]
            )
            if category == "math":
                second = V.verify_math_answer(second)
                if V.extract_last_number(answer) != V.extract_last_number(second):
                    needs_escalation = True
            else:
                first_concl = V.extract_named_conclusion(answer, prompt)
                second_concl = V.extract_named_conclusion(second, prompt)
                if first_concl is None or first_concl != second_concl:
                    needs_escalation = True

    except Exception:
        print(f"[warn] local inference failed for {task_id}:\n{traceback.format_exc()}", file=sys.stderr)
        answer = ""
        needs_escalation = True

    if needs_escalation:
        try:
            fw_sys, fw_user = build_fireworks_prompt(category, prompt)
            _, _, opts = build_local_prompt(category, prompt)
            answer = fireworks_client.call(fw_sys, fw_user, max_tokens=opts["max_tokens"])
            used_fireworks = True
        except Exception:
            print(f"[error] fireworks escalation failed for {task_id}:\n{traceback.format_exc()}", file=sys.stderr)
            if not answer:
                answer = "Unable to produce an answer for this task."

    print(f"[info] {task_id} -> category={category} fireworks={used_fireworks}", file=sys.stderr)
    return {"task_id": task_id, "answer": answer.strip()}


def main() -> int:
    input_path = find_input_path()
    with open(input_path, "r") as f:
        tasks = json.load(f)

    if not local_model.wait_until_ready():
        print("[warn] local model server never became ready; all tasks will escalate to Fireworks", file=sys.stderr)

    results = []
    for task in tasks:
        try:
            results.append(process_task(task))
        except Exception:
            print(f"[error] unrecoverable failure on task {task.get('task_id')}:\n{traceback.format_exc()}", file=sys.stderr)
            results.append({
                "task_id": task.get("task_id", "unknown"),
                "answer": "Unable to produce an answer for this task.",
            })

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[info] wrote {len(results)} results to {OUTPUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
