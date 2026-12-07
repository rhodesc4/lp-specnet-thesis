"""Pack completed cluster studies or import them locally without merging/overwriting."""
import argparse
import io
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import zipfile
import numpy as np

# Direct script execution must use this checkout, including when an older package is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lpspecnet.matched import REPO, canonical, digest, read_json, safe_name
from lpspecnet.matched_analysis import load_study


CHECKPOINT_SUFFIXES={".pt",".pth",".ckpt"}


def validate_bundle(root, study, include_checkpoints=True):
    results=Path(root)/"results"/study
    protocol,_,runs=load_study(results)
    if include_checkpoints and protocol.get("kind") == "inference_timing":
        raise ValueError("Timing studies do not contain checkpoints; use the default compact pack.")
    if protocol["study"]!=study:raise ValueError("Study name does not match archive paths.")
    for name in ("protocol.json","manifest.json","jobs.json","source_manifest.json"):
        if read_json(Path(root)/"runs"/study/name)!=read_json(results/"provenance"/name):
            raise ValueError(f"Run/result provenance differs: {name}")
    if protocol.get("config",{}).get("experiment") == "outex_training_check_v1":
        if read_json(Path(root)/"runs"/study/"selection.json") != read_json(results/"provenance/selection.json"):
            raise ValueError("Run/result learning-rate selection differs.")
    source=read_json(results/"provenance/source_manifest.json")
    with zipfile.ZipFile(results/"provenance/source_snapshot.zip") as snapshot:
        if sorted(snapshot.namelist())!=sorted(source):raise ValueError("Source snapshot file list differs.")
        for name,sha in source.items():
            if digest(snapshot.read(name))!=sha:raise ValueError(f"Source snapshot checksum mismatch: {name}")
    for run in runs:
        directory=Path(root)/"runs"/study/run["job"]["run_id"]
        if read_json(directory/"status.json")["state"]!="complete":raise ValueError("Run is still active/incomplete.")
        if include_checkpoints and digest((directory/"last.pt").read_bytes())!=run["metadata"]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {directory.name}")


def pack(root, study, output, include_checkpoints=False, keep_logits=False):
    root,output=Path(root),Path(output);safe_name(study)
    validate_bundle(root,study,include_checkpoints)
    if output.exists():raise FileExistsError(output)
    roots=[root/"runs"/study,root/"results"/study]
    if not all(p.is_dir() for p in roots):raise ValueError("Both runs and results directories are required.")
    transfer_path=root/"runs"/study/"transfer.json"
    paths=sorted(p for parent in roots for p in parent.rglob("*")
                 if p.is_file() and p.name!=".lock" and p!=transfer_path
                 and (include_checkpoints or p.suffix.lower() not in CHECKPOINT_SUFFIXES))
    if any(p.is_symlink() for p in paths):raise ValueError("Study contains symlinks; refusing a nonportable archive.")
    # Rewrite only archive entries; the original cluster results stay byte-for-byte intact.
    replacements={}
    if not keep_logits:
        for complete_path in sorted(roots[1].glob("*/complete.json")):
            original=read_json(complete_path);complete=read_json(complete_path);converted={}
            for name in ("physical.npz","exact_roll.npz"):
                path=complete_path.parent/name
                if not path.exists():continue
                with np.load(path,allow_pickle=False) as archive:
                    if "logits" not in archive.files:continue
                    arrays={k:archive[k] for k in archive.files}
                logits=arrays.pop("logits")
                arrays["predictions"]=logits.argmax(-1).astype(np.min_scalar_type(logits.shape[-1]-1))
                buffer=io.BytesIO();np.savez_compressed(buffer,**arrays)
                replacements[path]=buffer.getvalue()
                converted[name]=original["artifacts"][name]
                complete["artifacts"][name]=digest(replacements[path])
            if converted:
                complete["compaction"]={"operation":"argmax_class_indices_v1",
                    "source_complete_sha256":digest(complete_path.read_bytes()),"source_artifacts":converted}
                replacements[complete_path]=canonical(complete)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("xb") as raw:
        with tarfile.open(fileobj=raw,mode="w:gz") as archive:
            payload=canonical({"schema":1,"checkpoints_included":include_checkpoints})
            entry=tarfile.TarInfo(str(transfer_path.relative_to(root)));entry.size=len(payload)
            archive.addfile(entry,io.BytesIO(payload))
            for path in paths:
                if path in replacements:
                    payload=replacements[path];entry=tarfile.TarInfo(str(path.relative_to(root)));entry.size=len(payload)
                    archive.addfile(entry,io.BytesIO(payload))
                else:archive.add(path,arcname=str(path.relative_to(root)),recursive=False)
    print(f"Packed {len(paths)+1} files; checkpoints {'included' if include_checkpoints else 'excluded'}: {output}")
    print(f"Archive size: {output.stat().st_size/1024**2:.1f} MiB; score compaction {'disabled' if keep_logits else 'enabled'}")


def import_study(root, archive_path):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive_path,"r:gz") as archive:
        members=archive.getmembers();seen=set();studies=set()
        for member in members:
            path=PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts or len(path.parts)<3 or path.parts[0] not in {"runs","results"}:
                raise ValueError(f"Unsafe/unexpected archive member: {member.name}")
            if member.name in seen:raise ValueError("Duplicate archive member.")
            seen.add(member.name);studies.add(safe_name(path.parts[1]))
        if len(studies)!=1:raise ValueError("Archive must contain exactly one study.")
        study=studies.pop()
        if any((root/folder/study).exists() for folder in ("runs","results")):
            raise FileExistsError("Study already exists locally. Import into a separate root; never merge runs.")
        with tempfile.TemporaryDirectory(prefix=".matched-import-",dir=root) as staging:
            staging=Path(staging)
            for member in members:
                path=staging/member.name;path.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as source,path.open("xb") as destination:shutil.copyfileobj(source,destination)
            marker=staging/"runs"/study/"transfer.json"
            include_checkpoints=True  # Older archives always included checkpoints.
            if marker.exists():
                transfer=read_json(marker)
                if transfer.get("schema")!=1 or type(transfer.get("checkpoints_included")) is not bool:
                    raise ValueError("Invalid transfer manifest.")
                include_checkpoints=transfer["checkpoints_included"]
            if not include_checkpoints and any(Path(m.name).suffix.lower() in CHECKPOINT_SUFFIXES for m in members):
                raise ValueError("Checkpoint found in an archive marked as excluding checkpoints.")
            validate_bundle(staging,study,include_checkpoints)
            for folder in ("runs","results"):
                (root/folder).mkdir(exist_ok=True)
                (staging/folder/study).rename(root/folder/study)
    print(f"Imported and validated {study} into {root.resolve()}")
    return study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    p=subs.add_parser("pack");p.add_argument("--root",type=Path,default=REPO)
    p.add_argument("--study",required=True,type=safe_name);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--include-checkpoints",action="store_true",help="Include model/optimizer checkpoints; omitted by default.")
    p.add_argument("--keep-logits",action="store_true",help="Keep full class scores instead of compact predicted classes.")
    p=subs.add_parser("import");p.add_argument("--root",type=Path,default=REPO)
    p.add_argument("--archive",required=True,type=Path)
    args=parser.parse_args()
    if args.command=="pack":pack(args.root,args.study,args.output,args.include_checkpoints,args.keep_logits)
    else:import_study(args.root,args.archive)


if __name__=="__main__":main()
