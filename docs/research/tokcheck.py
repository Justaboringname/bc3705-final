import sys, json
from tokenizers import Tokenizer
from transformers import AutoTokenizer
d = sys.argv[1]
raw = Tokenizer.from_file(d + "/tokenizer.json")
e = raw.encode("<think>\n", add_special_tokens=False)
print("raw tokenizers:", e.ids, e.tokens)
print("raw vocab with added:", raw.get_vocab_size(with_added_tokens=True))
j = json.load(open(d + "/tokenizer.json"))
ids = sorted(t["id"] for t in j["added_tokens"])
print("added_tokens in tokenizer.json:", len(ids), ids[0], ids[-1])
tc = json.load(open(d + "/tokenizer_config.json"))
print("added_tokens_decoder in tokenizer_config:", len(tc.get("added_tokens_decoder", {})))
at = AutoTokenizer.from_pretrained(d)
print("AutoTokenizer <think>\\n:", at("<think>\n", add_special_tokens=False)["input_ids"], "default:", at("<think>\n")["input_ids"])
print("AutoTokenizer \\n</think>\\n\\n:", at("\n</think>\n\n", add_special_tokens=False)["input_ids"])
print("eos:", at.eos_token, at.eos_token_id, "pad:", at.pad_token, at.pad_token_id)
print("vision_pad id:", at.convert_tokens_to_ids("<|vision_pad|>"))
print("digits:", at("x = 12345.678", add_special_tokens=False)["input_ids"], at.convert_ids_to_tokens(at("x = 12345.678", add_special_tokens=False)["input_ids"]))
