#!/usr/bin/env python3
"""Bounded native-filesystem staging; scientific sources and queue stay frozen."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def now():return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def manifest(root):
    result={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError('Refuse symlinks inside staged output')
        if path.is_file():result[str(path.relative_to(root))]=file_hash(path)
    return result


def job_complete(state,name):return any(j['name']==name and j['status']=='completed' for j in state['jobs'])


class Stager:
    def __init__(self,campaign,native,min_free=3.5*2**30):
        self.campaign=Path(campaign).resolve();self.native=Path(native).resolve();self.min_free=min_free
        self.peak_bytes=3*2**30;self.reserve_bytes=2*2**30
        self.native.mkdir(parents=True,exist_ok=True)
        self.sidecar=self.campaign/'performance_staging';self.sidecar.mkdir(exist_ok=True)
        self.status=self.sidecar/'status.json'
        if self.status.exists():
            self.state=json.loads(self.status.read_text())
            if self.state['campaign']!=str(self.campaign) or self.state['native_root']!=str(self.native):raise ValueError('Staging root changed')
        else:self.state=dict(campaign=str(self.campaign),native_root=str(self.native),entries=[],created_at=now())

    def save(self):
        self.state['updated_at']=now()
        temporary=self.status.with_suffix('.tmp');temporary.write_text(json.dumps(self.state,indent=2)+'\n');os.replace(temporary,self.status)

    def stage(self,kind,name,completion_job):
        if kind not in ('trials','full') or not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in name):raise ValueError('Unsafe staging name')
        if any(e['kind']==kind and e['name']==name for e in self.state['entries']):return False
        if sum(e['phase'] in ('planned','staged','archiving') for e in self.state['entries'])>=2:return False
        reserved=0
        for entry in self.state['entries']:
            if entry['phase'] not in ('planned','staged','archiving'):continue
            used=0
            for path in (self.native/entry['kind']/entry['name']).rglob('*'):
                try:
                    if path.is_file():used+=path.stat().st_size
                except FileNotFoundError:pass
            reserved+=max(0,self.peak_bytes-used)
        required=max(self.min_free,self.reserve_bytes+reserved+self.peak_bytes)
        if shutil.disk_usage(self.native).free<required:return False
        link=self.campaign/kind/name
        if link.exists() or link.is_symlink():return False
        target=self.native/kind/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise ValueError('Unregistered staging directory already exists')
        target.mkdir();link.parent.mkdir(parents=True,exist_ok=True)
        entry=dict(kind=kind,name=name,completion_job=completion_job,phase='planned',created_at=now())
        self.state['entries'].append(entry);self.save()
        try:link.symlink_to(target)
        except FileExistsError:
            target.rmdir();entry['phase']='skipped_existing';self.save();return False
        entry['phase']='staged';self.save();return True

    def archive(self,entry):
        if entry['phase']=='archived':return
        kind=entry['kind'];name=entry['name'];source=self.native/kind/name
        link=self.campaign/kind/name;destination=self.campaign/'.checkpoint_archive'/kind/name
        if not link.is_symlink() or link.readlink() not in (source,destination):raise ValueError('Canonical staging link changed')
        if link.readlink()==destination:
            # A crash can interrupt cleanup after a successful atomic publish.
            # The saved full manifest remains authoritative; remaining native
            # files may be only a subset and must never overwrite that manifest.
            expected=entry['files_sha256']
            if manifest(destination)!=expected:raise ValueError('Published archive changed')
            if source.exists():
                if not source.resolve().is_relative_to(self.native):raise ValueError('Staging path escaped native root')
                remaining=manifest(source)
                if any(key not in expected or value!=expected[key] for key,value in remaining.items()):raise ValueError('Unexpected native cleanup remainder')
                shutil.rmtree(source)
            entry.update(phase='archived',archived_at=now());self.save();return
        if not source.exists():
            if link.readlink()!=destination or not destination.exists():raise ValueError('Missing canonical data')
            if manifest(destination)!=entry['files_sha256']:raise ValueError('Archived output changed')
            entry['phase']='archived';self.save();return
        if not source.resolve().is_relative_to(self.native):raise ValueError('Staging path escaped native root')
        start=time.monotonic();expected=manifest(source)
        entry.update(phase='archiving',files_sha256=expected);self.save()
        destination.parent.mkdir(parents=True,exist_ok=True)
        partial=destination.with_name('.'+name+'.copying')
        if destination.exists():
            if manifest(destination)!=expected:raise ValueError('Existing archive differs from canonical staging')
        else:
            if partial.exists():shutil.rmtree(partial)
            shutil.copytree(source,partial)
            for path in partial.rglob('*'):
                if path.is_file():
                    with path.open('rb') as stream:os.fsync(stream.fileno())
            if manifest(partial)!=expected:raise ValueError('Archive verification failed; native data retained')
            if manifest(source)!=expected:raise ValueError('Native output changed during copy; original path retained')
            os.replace(partial,destination)
        if manifest(source)!=expected:raise ValueError('Native output changed before publication')
        pointer=link.with_name('.'+name+'.archive_link')
        if pointer.is_symlink():pointer.unlink()
        elif pointer.exists():raise ValueError('Unexpected staging pointer path')
        pointer.symlink_to(destination);os.replace(pointer,link)
        # Only delete this controller's verified duplicate after the canonical
        # path points at its complete, fsynced archive. No active job may write it.
        if manifest(source)!=expected:raise ValueError('Native output changed before cleanup')
        shutil.rmtree(source)
        entry.update(phase='archived',archived_at=now(),transfer_seconds=time.monotonic()-start);self.save()

    def recover(self):
        for entry in self.state['entries']:
            if entry['phase']!='planned':continue
            source=self.native/entry['kind']/entry['name'];link=self.campaign/entry['kind']/entry['name']
            if link.is_symlink() and link.readlink()==source:entry['phase']='staged'
            elif not link.exists() and not link.is_symlink():link.symlink_to(source);entry['phase']='staged'
            else:
                if source.exists():source.rmdir()
                entry['phase']='skipped_existing'
        self.save()

    def run(self,interval=5):
        self.state.update(status='running',pid=os.getpid(),controller_sha256=file_hash(Path(__file__).resolve()),scientific_protocol_changed=False)
        self.recover()
        try:
            while True:
                state=json.loads((self.campaign/'pipeline_status.json').read_text())
                for entry in self.state['entries']:
                    if entry['phase'] in ('staged','archiving') and job_complete(state,entry['completion_job']):self.archive(entry)
                # Link only the next queued trial; keep the active run untouched.
                for job in state['jobs']:
                    if job['name'].startswith('trial_') and job['status']=='queued':
                        self.stage('trials',job['name'][6:],job['name']);break
                selected=self.campaign/'selection.json'
                if selected.exists():
                    for winner in json.loads(selected.read_text())['winners']:
                        if any(j['name']=='full_'+winner['input'] and j['status']=='queued' for j in state['jobs']):
                            self.stage('full',winner['name'],'test_'+winner['input'])
                self.state.update(pipeline_state=state['status'],current_stage=state.get('current_stage'),free_native_gib=shutil.disk_usage(self.native).free/2**30)
                if state['status'] in ('completed','failed'):
                    self.state['status']='completed' if state['status']=='completed' else 'pipeline_stopped';self.save();return
                self.save();time.sleep(interval)
        except BaseException as error:
            self.state.update(status='failed',error=repr(error));self.save();raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--native',type=Path,required=True)
    args=parser.parse_args();stager=Stager(args.campaign,args.native)
    if args.campaign.stat().st_dev==args.native.stat().st_dev:raise ValueError('Staging must use a different native filesystem')
    with (stager.sidecar/'controller.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);stager.run()


if __name__=='__main__':main()
