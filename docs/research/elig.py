import sys, pyarrow.parquet as pq
from transformers import AutoTokenizer
S = pq.read_table(sys.argv[1], columns=['uuid','problem','reasoning_content','content']).to_pandas()
tk = AutoTokenizer.from_pretrained(sys.argv[2])
INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
def ntok(s): return len(tk(s, add_special_tokens=False)["input_ids"])
with open(sys.argv[3], "w") as f:
    for r in S.itertuples():
        n = ntok(f"Problem:\n{r.problem}{INSTR}\n\nSolution:\n<think>\n") + ntok(f"{r.reasoning_content}\n</think>\n\n{r.content}") + 1
        f.write(f"{r.uuid}\t{n}\n")
