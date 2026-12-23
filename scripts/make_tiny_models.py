"""Build tiny random-init models + a locally trained WordPiece tokenizer so the whole pipeline can be
smoke-tested OFFLINE (no Hugging Face access). Never used for reported results."""
import sys
from pathlib import Path
from tokenizers import BertWordPieceTokenizer
from transformers import T5Config, T5ForConditionalGeneration, BertConfig, BertForSequenceClassification, GPT2Config, GPT2LMHeadModel, BertTokenizerFast


def build(out: Path, corpus):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "corpus.txt"
    tmp.write_text("\n".join(corpus))
    wp = BertWordPieceTokenizer(lowercase=True)
    wp.train([str(tmp)], vocab_size=1500, min_frequency=2)
    (out / "tok").mkdir(exist_ok=True)
    wp.save_model(str(out / "tok"))
    tok = BertTokenizerFast(str(out / "tok" / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(out / "bert")
    tok.save_pretrained(out / "lm")
    V = len(tok)
    BertForSequenceClassification(BertConfig(vocab_size=V, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                             intermediate_size=128, max_position_embeddings=256, num_labels=2)).save_pretrained(out / "bert")
    cfg = GPT2Config(vocab_size=V, n_embd=64, n_layer=2, n_head=2, n_positions=512, bos_token_id=tok.cls_token_id,
                     eos_token_id=tok.sep_token_id, pad_token_id=tok.pad_token_id)
    GPT2LMHeadModel(cfg).save_pretrained(out / "lm")
    tok.save_pretrained(out / "t5")
    T5ForConditionalGeneration(T5Config(vocab_size=V, d_model=64, d_kv=16, d_ff=128, num_layers=2, num_heads=2, decoder_start_token_id=tok.pad_token_id, pad_token_id=tok.pad_token_id, eos_token_id=tok.sep_token_id)).save_pretrained(out / "t5")
    return out


if __name__ == "__main__":
    import pandas as pd
    sys.path.insert(0, "src")
    from fairaudit.data.babe import load_babe
    df = load_babe(sys.argv[1])
    build(Path(sys.argv[2]), df.text.tolist() + ["you may terminate this agreement at any time", "the company shall not be liable"] * 20)
    print("tiny models at", sys.argv[2])
