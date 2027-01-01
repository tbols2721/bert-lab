"""Manual BERT masked-token inference for an explicitly supplied trusted NeMo archive."""
import argparse
import io
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from tokenizers import BertWordPieceTokenizer

from archive_reader import _archive_fields


def _integer(config, name, low, high):
    value = config.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'Unsupported model field: {name}.')
    return value


class Bert:
    def __init__(self, archive, vocab, device='cpu'):
        if device not in {'cpu','cuda'}:
            raise ValueError('Device must be cpu or cuda.')
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available.')
        self.device = device
        vocab = Path(vocab)
        if not vocab.is_file() or not 0 < vocab.stat().st_size <= 4*1024*1024:
            raise ValueError('Expected a bounded local vocabulary file.')
        self.tokenizer = BertWordPieceTokenizer(str(vocab), lowercase=True)
        fields = _archive_fields(archive)
        config = yaml.safe_load(fields['model_config.yaml'])['language_model']['config']
        if not isinstance(config, dict):
            raise ValueError('Invalid checkpoint configuration.')
        self.layers = _integer(config,'num_hidden_layers',1,24)
        self.heads = _integer(config,'num_attention_heads',1,32)
        self.width = _integer(config,'hidden_size',1,2048)
        self.limit = _integer(config,'max_position_embeddings',3,512)
        self.vocab_size = _integer(config,'vocab_size',5,65536)
        if self.width % self.heads or self.tokenizer.get_vocab_size() != self.vocab_size:
            raise ValueError('Vocabulary or attention dimensions do not match the model.')
        for token in ('[PAD]','[UNK]','[CLS]','[SEP]','[MASK]'):
            if self.tokenizer.token_to_id(token) is None:
                raise ValueError('Vocabulary is missing a required special token.')
        # Trusted local checkpoint only; weights_only is necessary but not a sandbox.
        weights = torch.load(io.BytesIO(fields['model_weights.ckpt']), map_location='cpu', weights_only=True)
        if not isinstance(weights, dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in weights.items()):
            raise ValueError('Unsupported checkpoint tensor mapping.')
        self._validate(weights)
        self.w = {k: v.to(device) for k,v in weights.items() if k in self._required}

    def _validate(self, weights):
        required = set()
        def tensor(name, shape):
            value = weights.get(name)
            if value is None or tuple(value.shape)!=shape or not value.is_floating_point():
                raise ValueError(f'Checkpoint tensor shape or type mismatch: {name}.')
            required.add(name)
        def linear(name, out_dim, in_dim):
            tensor(name+'.weight',(out_dim,in_dim)); tensor(name+'.bias',(out_dim,))
        def norm(name):
            tensor(name+'.weight',(self.width,)); tensor(name+'.bias',(self.width,))
        emb='bert_model.embeddings.'
        tensor(emb+'word_embeddings.weight',(self.vocab_size,self.width))
        tensor(emb+'position_embeddings.weight',(self.limit,self.width))
        ty=weights.get(emb+'token_type_embeddings.weight')
        if ty is None or ty.ndim != 2 or not 1 <= ty.shape[0] <= 16:
            raise ValueError('Invalid token type embeddings.')
        tensor(emb+'token_type_embeddings.weight',(ty.shape[0],self.width)); norm(emb+'LayerNorm')
        for i in range(self.layers):
            base=f'bert_model.encoder.layer.{i}.'
            for kind in ('query','key','value'):
                linear(base+'attention.self.'+kind,self.width,self.width)
            linear(base+'attention.output.dense',self.width,self.width); norm(base+'attention.output.LayerNorm')
            intermediate=weights.get(base+'intermediate.dense.weight')
            if intermediate is None or intermediate.ndim != 2 or not 1 <= intermediate.shape[0] <= 8192:
                raise ValueError('Invalid feed-forward dimension.')
            n=intermediate.shape[0]
            linear(base+'intermediate.dense',n,self.width); linear(base+'output.dense',self.width,n); norm(base+'output.LayerNorm')
        linear('mlm_classifier.dense',self.width,self.width); norm('mlm_classifier.norm')
        linear('mlm_classifier.mlp.layer0',self.vocab_size,self.width)
        if len({weights[k].dtype for k in required}) != 1:
            raise ValueError('Mixed tensor dtypes are not supported by this reference.')
        self._required=required

    def linear(self, x, name):
        return F.linear(x,self.w[name+'.weight'],self.w[name+'.bias'])

    def norm(self, x, name):
        return F.layer_norm(x,(self.width,),self.w[name+'.weight'],self.w[name+'.bias'],eps=1e-12)

    def block(self, x, index):
        """Bidirectional self-attention, feed-forward, residuals and normalization."""
        base=f'bert_model.encoder.layer.{index}.'
        def heads(kind):
            proj=self.linear(x,base+'attention.self.'+kind)
            return proj.view(len(x),self.heads,-1).transpose(0,1).unsqueeze(0)
        context=F.scaled_dot_product_attention(heads('query'),heads('key'),heads('value'))
        context=context.squeeze(0).transpose(0,1).reshape_as(x)
        x=self.norm(x+self.linear(context,base+'attention.output.dense'),base+'attention.output.LayerNorm')
        hidden=F.gelu(self.linear(x,base+'intermediate.dense'))
        return self.norm(x+self.linear(hidden,base+'output.dense'),base+'output.LayerNorm')

    @torch.inference_mode()
    def predict(self,text):
        if not isinstance(text,str) or len(text)>4096 or text.count('[MASK]')!=1:
            raise ValueError('Use exactly one [MASK] and at most 4,096 characters.')
        ids=self.tokenizer.encode(text.strip()).ids
        if len(ids)>self.limit:
            raise ValueError(f'Shorten the sentence. It uses {len(ids)} of {self.limit} tokens.')
        mask_id=self.tokenizer.token_to_id('[MASK]')
        if ids.count(mask_id)!=1:
            raise ValueError('Use exactly one [MASK].')
        emb='bert_model.embeddings.'
        tokens=torch.tensor(ids,device=self.device)
        x=(self.w[emb+'word_embeddings.weight'][tokens]+self.w[emb+'position_embeddings.weight'][:len(ids)]+self.w[emb+'token_type_embeddings.weight'][0])
        x=self.norm(x,emb+'LayerNorm')
        for i in range(self.layers): x=self.block(x,i)
        hidden=F.gelu(self.linear(x[ids.index(mask_id)],'mlm_classifier.dense'))
        logits=self.linear(self.norm(hidden,'mlm_classifier.norm'),'mlm_classifier.mlp.layer0')
        scores,indices=logits.float().softmax(dim=-1).topk(5)
        if not torch.isfinite(scores).all():
            raise RuntimeError('Model returned nonfinite scores.')
        return [{'token':self.tokenizer.id_to_token(i),'probability':p} for i,p in zip(indices.tolist(),scores.tolist())]


def main(argv=None):
    parser=argparse.ArgumentParser(description='Local BERT masked-token inference; trusted checkpoint required')
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--vocab',required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('sentence',nargs='+')
    args=parser.parse_args(argv)
    model=Bert(args.checkpoint,args.vocab,args.device)
    for sentence in args.sentence:
        print(sentence)
        for row in model.predict(sentence): print(f"  {row['token']:18} {row['probability']:.4%}")

if __name__=='__main__': main()
