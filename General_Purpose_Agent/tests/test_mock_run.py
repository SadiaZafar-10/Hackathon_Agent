"""Mock-based end-to-end test: exercises classification, prompt building,
validators, and the escalation decision in main.process_task WITHOUT needing
Docker, Ollama, or a real Fireworks key. Run with:

    python3 tests/test_mock_run.py

It monkey-patches local_model.generate and fireworks_client.call so we can
assert on routing behavior (who gets called, and when escalation fires).
"""
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import classify  # noqa: E402
import local_model  # noqa: E402
import fireworks_client  # noqa: E402
import main  # noqa: E402

SAMPLE_TASKS = json.loads((Path(__file__).resolve().parent.parent / "sample_input" / "tasks.json").read_text())

# Good, category-appropriate canned answers keyed by expected classification,
# used to verify that a competent local model is never escalated.
GOOD_ANSWERS = {
    "factual": "Canberra is the capital of Australia, and it lies near Lake Burley Griffin.",
    "math": "240 * 0.15 = 36 sold Monday. 240 - 36 - 60 = 144 remain.\nAnswer: 144",
    "sentiment": "Sentiment: Mixed. Justification: praises battery life but criticizes screen durability.",
    "summarization": "Fireworks AI offers fast, affordable inference infrastructure so teams can run production models without managing their own GPUs.",
    "ner": "Maria Sanchez - PERSON\nFireworks AI - ORGANIZATION\nBerlin - LOCATION\nlast March - DATE",
    "code_debugging": "Bug: it always returns nums[0] instead of scanning the list.\n```python\ndef get_max(nums):\n    result = nums[0]\n    for n in nums[1:]:\n        if n > result:\n            result = n\n    return result\n```",
    "code_generation": "```python\ndef second_largest(nums):\n    uniq = sorted(set(nums), reverse=True)\n    return uniq[1] if len(uniq) > 1 else None\n```",
    "logic": "Sam does not own the bird, Jo owns the dog, so Sam owns the cat and Lee owns the bird.\nAnswer: Sam",
}

BAD_ANSWERS = {
    "factual": "I don't know.",
    "math": "I'm not sure how to solve this.",
    "sentiment": "",
    "summarization": "",
    "ner": "I cannot find anything.",
    "code_debugging": "I don't know what's wrong.",
    "code_generation": "I cannot write this.",
    "logic": "I'm not sure.",
}


def run_scenario(name, answer_bank, expect_escalation):
    call_log = {"local": 0, "fireworks": 0}

    def fake_local_generate(prompt, system="", temperature=0.2, max_tokens=400, timeout=90):
        call_log["local"] += 1
        category = classify.classify(prompt)
        return answer_bank[category]

    def fake_fireworks_call(system, user, max_tokens=300, temperature=0.2):
        call_log["fireworks"] += 1
        category = classify.classify(user)
        return f"[fireworks-fallback] {GOOD_ANSWERS[category]}"

    def fake_wait_ready():
        return True

    orig_generate, orig_call, orig_wait = local_model.generate, fireworks_client.call, local_model.wait_until_ready
    local_model.generate = fake_local_generate
    fireworks_client.call = fake_fireworks_call
    local_model.wait_until_ready = fake_wait_ready

    try:
        results = [main.process_task(t) for t in SAMPLE_TASKS]
    finally:
        local_model.generate, fireworks_client.call, local_model.wait_until_ready = orig_generate, orig_call, orig_wait

    print(f"\n=== scenario: {name} ===")
    print(f"local calls: {call_log['local']}, fireworks calls: {call_log['fireworks']}")

    assert len(results) == len(SAMPLE_TASKS), "must return one result per task"
    for r in results:
        assert set(r.keys()) == {"task_id", "answer"}, f"bad schema: {r}"
        assert isinstance(r["answer"], str) and r["answer"], f"empty/non-string answer: {r}"

    if expect_escalation:
        assert call_log["fireworks"] > 0, "expected escalation to Fireworks but none happened"
    else:
        assert call_log["fireworks"] == 0, "unexpected escalation to Fireworks on good local answers"

    for r in results:
        print(f"  {r['task_id']}: {r['answer'][:80]!r}")

    return results


def test_classification():
    expected = {
        "practice-01": "factual",
        "practice-02": "math",
        "practice-03": "sentiment",
        "practice-04": "summarization",
        "practice-05": "ner",
        "practice-06": "code_debugging",
        "practice-07": "logic",
        "practice-08": "code_generation",
    }
    print("\n=== scenario: classification ===")
    for task in SAMPLE_TASKS:
        got = classify.classify(task["prompt"])
        want = expected[task["task_id"]]
        print(f"  {task['task_id']}: got={got} want={want}")
        assert got == want, f"{task['task_id']}: expected {want}, got {got}"


def test_output_file_written(tmp_results_path):
    good_local = lambda prompt, system="", temperature=0.2, max_tokens=400, timeout=90: GOOD_ANSWERS[classify.classify(prompt)]
    orig_generate, orig_wait = local_model.generate, local_model.wait_until_ready
    local_model.generate = good_local
    local_model.wait_until_ready = lambda: True
    orig_input_env = main.os.environ.get("TASKS_INPUT_PATH")
    orig_output_env = main.OUTPUT_PATH
    main.os.environ["TASKS_INPUT_PATH"] = str(Path(__file__).resolve().parent.parent / "sample_input" / "tasks.json")
    main.OUTPUT_PATH = str(tmp_results_path)
    try:
        rc = main.main()
    finally:
        local_model.generate, local_model.wait_until_ready = orig_generate, orig_wait
        if orig_input_env is not None:
            main.os.environ["TASKS_INPUT_PATH"] = orig_input_env
        else:
            main.os.environ.pop("TASKS_INPUT_PATH", None)
        main.OUTPUT_PATH = orig_output_env

    print(f"\n=== scenario: full main() run -> {tmp_results_path} ===")
    assert rc == 0
    data = json.loads(tmp_results_path.read_text())
    assert isinstance(data, list) and len(data) == len(SAMPLE_TASKS)
    for entry in data:
        assert "task_id" in entry and "answer" in entry
    print(f"  wrote {len(data)} valid entries, exit code {rc}")


if __name__ == "__main__":
    test_classification()
    run_scenario("good local answers (no escalation expected)", GOOD_ANSWERS, expect_escalation=False)
    run_scenario("bad local answers (escalation expected)", BAD_ANSWERS, expect_escalation=True)
    test_output_file_written(Path("/tmp/mock_results.json"))
    print("\nAll mock tests passed.")
