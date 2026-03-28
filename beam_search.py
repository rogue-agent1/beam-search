#!/usr/bin/env python3
"""beam_search - Beam search decoding algorithm."""
import sys,math,random
def beam_search(score_fn,vocab,start,max_len=20,beam_width=3):
    beams=[(0,[start])]
    for _ in range(max_len):
        candidates=[]
        for score,seq in beams:
            if seq[-1]=="<end>":candidates.append((score,seq));continue
            for token in vocab:
                new_score=score+score_fn(seq,token)
                candidates.append((new_score,seq+[token]))
        candidates.sort(key=lambda x:-x[0])
        beams=candidates[:beam_width]
        if all(seq[-1]=="<end>" for _,seq in beams):break
    return beams
if __name__=="__main__":
    vocab=["the","cat","sat","on","mat","a","big","<end>"]
    bigrams={"<start>":{"the":0.5,"a":0.3},"the":{"cat":0.4,"mat":0.2,"big":0.2},
        "a":{"cat":0.3,"big":0.4,"mat":0.1},"cat":{"sat":0.6,"<end>":0.2},
        "sat":{"on":0.8,"<end>":0.1},"on":{"the":0.5,"a":0.3,"mat":0.1},
        "big":{"cat":0.5,"mat":0.3},"mat":{"<end>":0.8}}
    def score_fn(seq,token):
        prev=seq[-1];probs=bigrams.get(prev,{})
        return math.log(probs.get(token,0.01))
    results=beam_search(score_fn,vocab,"<start>",beam_width=3)
    print("Beam search results:");
    for score,seq in results:print(f"  {score:.2f}: {' '.join(seq[1:])}")
