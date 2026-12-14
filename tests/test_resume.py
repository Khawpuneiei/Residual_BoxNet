"""Kill the supplied rollout entry point while its model is in a second batch."""
import os
import subprocess
import sys
import time
from pathlib import Path

from rg import boxnet
from rg.io import key, rows, write_rows

ROOT = Path(__file__).resolve().parents[1]

TOKENIZER = """
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, model):
        return cls()
    def apply_chat_template(self, messages, **kw):
        assert kw['enable_thinking']
        return messages[0]['content']
"""
ENGINE = """
from pathlib import Path
from types import SimpleNamespace
import os
import time

if os.name == 'nt':
    # The Linux-only rollout uses POSIX strftime directives.
    old_strftime = time.strftime
    time.strftime = lambda fmt, *args: old_strftime(fmt.replace('%F %T', '%Y-%m-%d %H:%M:%S'), *args)

class SamplingParams:
    def __init__(self, **kwargs):
        assert (kwargs['temperature'], kwargs['top_p'], kwargs['top_k']) == (0.6, 0.95, 20)

class LLM:
    def __init__(self, **kwargs):
        self.calls = 0
    def generate(self, prompts, params, **kwargs):
        self.calls += 1
        if self.calls == 2 and os.environ.get('PAUSE_TEST'):
            Path('second_batch').touch()
            time.sleep(90)
        time.sleep(.005)
        output = SimpleNamespace(text='</think>', finish_reason='stop', token_ids=[7])
        return [SimpleNamespace(outputs=[output]) for p in prompts]
"""


def test_killed_rollout_resumes_without_duplicates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("runs").mkdir()
    Path("vllm/lora").mkdir(parents=True)
    Path("vllm/__init__.py").write_text(ENGINE, encoding="utf-8")
    Path("vllm/lora/request.py").write_text("class LoRARequest: pass\n", encoding="utf-8")
    Path("transformers.py").write_text(TOKENIZER, encoding="utf-8")
    ps = boxnet.generate(2, 5, 1)
    write_rows("problems.jsonl", ps)
    output = Path("runs/test.jsonl")
    cmd = [sys.executable, "-m", "scripts.rollout", "--problems", "problems.jsonl", "--out",
           str(output), "--max-num-seqs", "1", "--seed", "1", "--k", "2", "--task", "boxnet"]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.Popen(cmd, env=dict(env, PAUSE_TEST="1"))
    try:
        deadline = time.monotonic() + 25
        while not Path("second_batch").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.03)
    finally:
        proc.kill()
        proc.wait(timeout=15)
    assert len(rows(output)) == 4
    with output.open("a", encoding="utf-8") as f:
        f.write('{"id": "incomplete')
    subprocess.run(cmd, env=env, check=True, timeout=25)
    records = rows(output)
    assert len(records) == 10
    assert set(map(key, records)) == {(p["id"], i) for p in ps for i in range(2)}
    subprocess.run(cmd, env=env, check=True, timeout=25)
    assert rows(output) == records
