import os, json
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf-cache")
from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager()
td = get_task_dict(["minerva_math500"], tm)
task = td["minerva_math500"]
task.set_fewshot_seed(seed=1234) if hasattr(task, "set_fewshot_seed") else None
docs = list(task.test_docs())
print("n_docs", len(docs), "keys", list(docs[0].keys()))
ctx = task.fewshot_context(docs[0], num_fewshot=4)
print("=== CONTEXT repr (first 600 chars) ===")
print(repr(ctx[:600]))
print("=== CONTEXT tail ===")
print(repr(ctx[-400:]))
print("gen_kwargs", task.config.generation_kwargs)
print("target_delimiter", repr(task.config.target_delimiter), "fewshot_delimiter", repr(task.config.fewshot_delimiter))
print("doc0 processed answer", repr(docs[0]["answer"]))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "minerva_math500_doc0_prompt.txt"), "w").write(ctx)
