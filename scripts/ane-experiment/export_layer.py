from pathlib import Path
import json, struct, sys
import numpy as np

mode, length = sys.argv[1], int(sys.argv[2])
folder = Path(f"{mode}-{length}")
folder.mkdir(exist_ok=True)
p = Path.home()/".cache/huggingface/hub/models--MediaTek-Research--Breeze-ASR-25/snapshots/cffe7ccb404d025296a00758d0a33468bec3a9d0/model.safetensors"
with p.open("rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
    def weight(name):
        row = header["model.encoder.layers.15."+name]
        assert row["dtype"] == "BF16"
        start, end = row["data_offsets"]
        f.seek(size+8+start)
        words = np.frombuffer(f.read(end-start), dtype="<u2").astype(np.uint32)
        return (words << 16).view(np.float32).reshape(row["shape"]).astype("<f2")
    names = ["fc1","fc2"] if mode == "ffn" else ["self_attn."+s+"_proj" for s in ("q","k","v","out")]+["self_attn_layer_norm","final_layer_norm","fc1","fc2"]
    weights = {}
    for n in names:
        for suffix in ("weight","bias"):
            if (n,suffix) != ("self_attn.k_proj","bias"):
                weights[n,suffix] = weight(n+"."+suffix)

def tensor(shape, dtype="fp16"):
    return f"tensor<{dtype},[{','.join(map(str,shape))}]>"
shape = (1,1,length,1280)
lines = [f"program(1.3) {{ func main<ios18>({tensor(shape)} x) {{"]
def emit(t, name, call, attr=""):
    lines.append(f'    {t} {name} = {call}[name=string("{name}"){attr}];')
def const(t, name, value):
    emit(t,name,"const()",f", val={t}({value})")
def vector(name, values):
    const(tensor([len(values)],"int32"), name, "["+",".join(map(str,values))+"]")
def op(name, fn, out, args):
    emit(tensor(out),name,f"{fn}({args})")
    return name
blob = bytearray(64)
for i, ((name,suffix), w) in enumerate(weights.items()):
    offset = (len(blob)+63)//64*64
    blob.extend(bytes(offset+64-len(blob)))
    struct.pack_into("<IIQQ",blob,offset,0xdeadbeef,1,w.nbytes,offset+64)
    blob.extend(w.tobytes())
    const(tensor(w.shape),name.replace(".","_")+"_"+suffix,f'BLOBFILE(path=string("@model_path/weights/weights.bin"),offset=uint64({offset}))')
struct.pack_into("<II",blob,0,len(weights),2)
(folder/"weights.bin").write_bytes(blob)
const("int32","last","-1")
const("fp16","epsilon","0.00001")
const("fp16","scale","0.125")
const("string","gelu_mode",'"EXACT"')
const("bool","no","false")
const("bool","yes","true")
vector("last_axis",[-1])
vector("head_shape",[1,length,20,64])
vector("head_perm",[0,2,1,3])
vector("back_shape",shape)

def linear(name, source, width, target):
    key = name.replace(".","_")
    args=f"x={source}, weight={key}_weight"
    if (name,"bias") in weights:
        args += f", bias={key}_bias"
    return op(target,"linear",(1,1,length,width),args)

def norm(name, source, target):
    return op(target,"layer_norm",shape,f"x={source}, axes=last_axis, epsilon=epsilon, gamma={name}_weight, beta={name}_bias")

base = "x"
if mode == "block":
    a = norm("self_attn_layer_norm","x","normalized")
    for key in "qkv":
        linear(f"self_attn.{key}_proj",a,1280,key+"_projected")
        op(key+"_shaped","reshape",(1,length,20,64),f"x={key}_projected, shape=head_shape")
        op(key,"transpose",(1,20,length,64),f"x={key}_shaped, perm=head_perm")
    op("qscaled","mul",(1,20,length,64),"x=q, y=scale")
    op("scores","matmul",(1,20,length,length),"x=qscaled, y=k, transpose_x=no, transpose_y=yes")
    op("attention","softmax",(1,20,length,length),"x=scores, axis=last")
    op("context","matmul",(1,20,length,64),"x=attention, y=v, transpose_x=no, transpose_y=no")
    op("merged","transpose",(1,length,20,64),"x=context, perm=head_perm")
    op("project_input","reshape",shape,"x=merged, shape=back_shape")
    linear("self_attn.out_proj","project_input",1280,"projection")
    base = op("residual","add",shape,"x=x, y=projection")
    a = norm("final_layer_norm",base,"ffn_in")
else:
    a = base
linear("fc1",a,5120,"up")
op("activated","gelu",(1,1,length,5120),"x=up, mode=gelu_mode")
linear("fc2","activated",1280,"down")
op("result","add",shape,f"x={base}, y=down")
lines.append("} -> (result); }")
(folder/"program.mil").write_text("\n".join(lines))
x=np.random.default_rng(47).normal(0,0.25,(length,1280)).astype("<f2").astype("<f4")
x.tofile(folder/"input.bin")
def lin(x,name):
    z=x@weights[name,"weight"].astype("f").T
    if (name,"bias") in weights: z+=weights[name,"bias"].astype("f")
    return z
def ln(x,name):
    z=x-x.mean(axis=-1,keepdims=True)
    return z/np.sqrt((z*z).mean(axis=-1,keepdims=True)+1e-5)*weights[name,"weight"]+weights[name,"bias"]
if mode=="block":
    z=ln(x,"self_attn_layer_norm")
    q,k,v=[lin(z,"self_attn."+key+"_proj").reshape(length,20,64).transpose(1,0,2) for key in "qkv"]
    score=(q*0.125)@k.transpose(0,2,1)
    score=np.exp(score-score.max(axis=-1,keepdims=True))
    att=(score/score.sum(axis=-1,keepdims=True))@v
    x=x+lin(att.transpose(1,0,2).reshape(length,1280),"self_attn.out_proj")
    z=ln(x,"final_layer_norm")
else:
    z=x
from scipy.special import erf
up=lin(z,"fc1")
(x+lin(up*0.5*(1+erf(up/np.sqrt(np.float32(2)))),"fc2")).astype("<f4").tofile(folder/"reference.bin")
