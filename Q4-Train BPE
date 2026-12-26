import regex as re  
def train_bpe(input_path,vocab_size,special_tokens):
    with open(input_path,encoding="utf-8",newline="") as f:
        text=f.read()

    vocab={} #tokens 
    for i in range(256):
        vocab[i]=bytes([i])
    for i in special_tokens:
        vocab[len(vocab)]=i.encode("utf-8")

    docs=[text] #spliiting at special token (AI)
    for i in sorted(special_tokens,key=len,reverse=True):
        new_docs=[]
        for j in docs:
            new_docs=new_docs+j.split(i)
        docs=new_docs

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""" #words to bytes
    words=[]
    for i in docs:
        for j in re.findall(PAT,i):
            word=[]
            for k in j.encode("utf-8"):
                word.append(bytes([k]))
            words.append(word)

    merges=[] #merging (making new tokens)
    while len(vocab)<vocab_size:
        counts={}
        for i in words:
            for j in range(len(word)-1):
                pair=(i[j],i[j+1])
                counts[pair]= counts.get(pair,0)+1
        if not counts:
            break
        top=max(counts,key=lambda pair:(counts[pair],pair))
        merges.append(top)
        new_token=top[0]+top[1]
        vocab[len(vocab)]=new_token
        for i in words:
            j=0
            while j<len(i)-1:
                if (i[j],i[j+1])==top:
                    word[i:i+2]=[new_token]
                i=i+1

    return vocab,merges
