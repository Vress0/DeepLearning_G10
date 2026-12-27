from family import *
def plus():
 names=['syntax','surface','rhythm']
 x={name:np.load(P/f'flash-{name}.npz') for name in names}
 assert all(np.array_equal(z['official_ids'],ds.ids) for z in x.values())
 signals={k:v['official'] for k,v in x.items()};signals['combined']=sum(signals.values())/3
 return signals
def run():
 ds.init();signals=plus()
 def test(tag,ix,b,z,base):
    return {k:modify(base,ds.l,F,np.c_[-v[ix]/2,v[ix]/2]) for k,v in signals.items()}
 replay('plus13',test,list(signals))
if __name__=='__main__':run()
