"""End-to-end run on the built-in toy model (CPU, ~10 s). Swap the model id and
dataset for a real run, e.g. so.Backbone("Qwen/Qwen2.5-VL-7B-Instruct", ...)."""
import probehead as so
from probehead.adapters.toy import make_toy_dataset

data = make_toy_dataset(900)
print("splits:", data.counts())

bb = so.Backbone("toy/causal-tiny", so.Prompt(question="Is this eligible?"), dtype="fp32")
print(bb)

feats = bb.extract(data, layers="auto", cache="feats/")

choice = so.select_layer(feats, data, task="eligible")
print(choice.report(), "\n")

bank = so.HeadBank(feats, data, layer=choice.layer)
bank.add("eligible", threshold="f1")
bank.add("promo", threshold={"precision": 0.8})
bank.fit()
print(bank.evaluate("test"), "\n")

version = bank.export("bundle/", backbone=bb)
print("exported bundle", version)

bundle = so.Bundle.load("bundle/")
out = bundle.predict(feats.at(choice.layer))
print("first 5 decisions:", out["_policy"]["any_fired"][:5], out["_policy"]["top_reason"][:5])
