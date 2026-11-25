"""Stream stored NPZ members to temporary arrays and count frozen target support in every split."""
import ctypes
import json
import lzma
import os
import struct
import subprocess
import tempfile

import numpy as np

from component_subset import OUT, DATA, dump


def unpack(split, folder):
    # ZIP_STORED archives have sequential local headers. Avoid a second multi-GB copy.
    arrays = {}
    with lzma.open(os.path.join(DATA, split+".npz.xz")) as f:
        while f.read(4) == b"PK\x03\x04":
            _, flags, method, _, _, _, packed, _, nlen, xlen = struct.unpack("<5H3I2H", f.read(26))
            assert method == 0 and flags == 0
            name = f.read(nlen).decode().removesuffix(".npy")
            extra = f.read(xlen)
            if packed == 0xffffffff:
                assert struct.unpack_from("<H",extra)[0]==1
                packed = struct.unpack_from("<Q",extra,12)[0]
            start=f.tell()
            version=np.lib.format.read_magic(f)
            shape, fortran, dtype=np.lib.format._read_array_header(f,version)
            assert not fortran
            length=int(np.prod(shape))*dtype.itemsize
            assert f.tell()-start+length == packed
            rotate=name=="edge_rot"
            dest=os.path.join(folder,name)
            with open(dest,"wb") as out:
                remaining=length
                block=24*262144
                while remaining:
                    data=f.read(min(block,remaining))
                    assert data
                    if rotate:
                        out.write((np.frombuffer(data,dtype).reshape(-1,3)!=0).any(axis=1).tobytes())
                    elif name!="colors":
                        out.write(data)
                    remaining-=len(data)
            if name!="colors":
                arrays[name]=np.memmap(dest,"u1" if rotate else dtype,"r",shape=(shape[0],) if rotate else shape)
    return arrays


def main():
    with open(os.path.join(OUT,"targets.json")) as f:
        targets=json.load(f)
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        lib=os.path.join(tmp,"scan.so")
        subprocess.run(["c++","-O3","-std=c++17","-shared","-fPIC",os.path.join(os.path.dirname(__file__),"scan_component_targets.cpp"),"-o",lib],check=True)
        scan=ctypes.CDLL(lib).scan
        scan.argtypes=[ctypes.c_char_p,ctypes.c_int64]+[ctypes.c_void_p]*10
        scan.restype=None
        spec=os.path.join(tmp,"targets.txt")
        with open(spec,"w") as f:
            print(len(targets),file=f)
            for target in targets:
                center,*arms=target["signature"]
                print(center,file=f)
                for stem,ports in arms:
                    print(stem,len(ports),*(x for p in ports for x in p),file=f)
        for split in ("sft","val","pt"):
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                a=unpack(split,folder)
                support=np.zeros((len(targets),2),dtype=np.int64)
                census=np.zeros(4,dtype=np.int64)
                keys=("node_ptr","edge_ptr","part_ids","edge_idx","edge_kind","edge_yaw","edge_flip","edge_rot")
                scan(spec.encode(),len(a["node_ptr"])-1,*(a[k].ctypes.data for k in keys),support.ctypes.data,census.ctypes.data)
                if split=="sft":
                    assert support[:,1].tolist()==[t["eligible_sft_support"] for t in targets]
                report[split]=dict(zip(("total","eligible","any_target","eligible_any_target"),census.tolist()))
                report[split]["support_all_and_eligible"]=support.tolist()
                del a
                print(split,census,flush=True)
    dump("split_census.json",report)


if __name__=="__main__":
    main()
