"""Actual model forward on a tiny generated checkpoint. No real model or GPU."""
import importlib.util
import io
import tarfile
import tempfile
from pathlib import Path
import unittest

AVAILABLE=all(importlib.util.find_spec(name) is not None for name in ('torch','yaml','tokenizers'))
if AVAILABLE:
    import torch
    import torch.nn.functional as F
    import yaml
    from bert import Bert,_archive_fields

@unittest.skipUnless(AVAILABLE,'Optional CPU tensor dependencies are not installed; no model tests were executed.')
class TinyBertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.vocab=cls.root/'synthetic.vocab'
        cls.vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n',encoding='utf8')
        cls.archive=cls.root/'synthetic.nemo'
        cfg={'language_model':{'config':{'num_hidden_layers':1,'num_attention_heads':2,'hidden_size':4,'max_position_embeddings':8,'vocab_size':8}}}
        generator=torch.Generator().manual_seed(91)
        def rand(shape):return torch.rand(shape,generator=generator)*.2-.1
        cls.w={}
        def linear(name,out_dim,in_dim):cls.w[name+'.weight']=rand((out_dim,in_dim));cls.w[name+'.bias']=rand((out_dim,))
        def norm(name):cls.w[name+'.weight']=torch.ones(4);cls.w[name+'.bias']=torch.zeros(4)
        emb='bert_model.embeddings.'
        cls.w[emb+'word_embeddings.weight']=rand((8,4));cls.w[emb+'position_embeddings.weight']=rand((8,4));cls.w[emb+'token_type_embeddings.weight']=rand((2,4));norm(emb+'LayerNorm')
        base='bert_model.encoder.layer.0.'
        for k in ('query','key','value'):linear(base+'attention.self.'+k,4,4)
        linear(base+'attention.output.dense',4,4);norm(base+'attention.output.LayerNorm');linear(base+'intermediate.dense',8,4);linear(base+'output.dense',4,8);norm(base+'output.LayerNorm')
        linear('mlm_classifier.dense',4,4);norm('mlm_classifier.norm');linear('mlm_classifier.mlp.layer0',8,4)
        # Make logits known while still executing the entire actual forward path.
        cls.w['mlm_classifier.mlp.layer0.weight']=torch.zeros(8,4)
        cls.w['mlm_classifier.mlp.layer0.bias']=torch.arange(8,dtype=torch.float32)
        buf=io.BytesIO();torch.save(cls.w,buf)
        with tarfile.open(cls.archive,'w:gz') as tar:
            for name,data in (('./model_config.yaml',yaml.safe_dump(cfg).encode()),('./model_weights.ckpt',buf.getvalue())):
                entry=tarfile.TarInfo(name);entry.size=len(data);tar.addfile(entry,io.BytesIO(data))
        cls.model=Bert(cls.archive,cls.vocab,'cpu')
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_actual_cpu_forward_known_probabilities(self):
        rows=self.model.predict('a [MASK] b')
        self.assertEqual([row['token'] for row in rows],['c','b','a','[MASK]','[SEP]'])
        expected=torch.softmax(torch.arange(8,dtype=torch.float32),dim=-1).topk(5).values.tolist()
        for row,value in zip(rows,expected,strict=True):self.assertAlmostEqual(row['probability'],value,places=6)
        self.assertLess(sum(row['probability'] for row in rows),1)
    def test_attention_matches_explicit_reference(self):
        x=torch.tensor([[.1,.2,.3,.4],[-.3,.4,.5,.1]])
        model=self.model;base='bert_model.encoder.layer.0.'
        def projection(kind):return F.linear(x,self.w[base+'attention.self.'+kind+'.weight'],self.w[base+'attention.self.'+kind+'.bias']).reshape(2,2,2).transpose(0,1)
        q,k,v=map(projection,('query','key','value'))
        context=(torch.softmax(q@k.transpose(-1,-2)/(2**.5),dim=-1)@v).transpose(0,1).reshape(2,4)
        def linear(value,name):return F.linear(value,self.w[name+'.weight'],self.w[name+'.bias'])
        def norm(value,name):return F.layer_norm(value,(4,),self.w[name+'.weight'],self.w[name+'.bias'],eps=1e-12)
        y=norm(x+linear(context,base+'attention.output.dense'),base+'attention.output.LayerNorm')
        expected=norm(y+linear(F.gelu(linear(y,base+'intermediate.dense')),base+'output.dense'),base+'output.LayerNorm')
        torch.testing.assert_close(model.block(x,0),expected,atol=1e-6,rtol=1e-6)
    def test_mask_and_limits(self):
        for sentence in ('','a','[MASK] [MASK]',None):
            with self.assertRaises(ValueError):self.model.predict(sentence)
        self.assertEqual(len(self.model.predict('a '*5+'[MASK]')),5)
        with self.assertRaises(ValueError):self.model.predict('a '*6+'[MASK]')
    def test_archive_does_not_extract_and_rejects_duplicate(self):
        trial=self.root/'bad.nemo'
        with tarfile.open(trial,'w:gz') as tar:
            for name in ('../../not-created','model_config.yaml','./model_config.yaml'):
                value=b'x';entry=tarfile.TarInfo(name);entry.size=len(value);tar.addfile(entry,io.BytesIO(value))
        with self.assertRaises(ValueError):_archive_fields(trial)
        self.assertFalse((self.root.parent.parent/'not-created').exists())

if __name__=='__main__':unittest.main()
