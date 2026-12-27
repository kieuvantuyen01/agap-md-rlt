"""Import only the instrumented metric_rlt module instead of the upstream file."""
import sys,importlib.util,os,json
from pathlib import Path
class Loader:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        if fullname=='agap_sat.metric_rlt':
            return importlib.util.spec_from_file_location(fullname,Path(__file__).with_name('overlay.py'))
sys.meta_path.insert(0,Loader())
from agap_sat.cli import main
from agap_sat.metric_rlt import C_RECORD
rc=main()
assert C_RECORD['arm']==os.environ['C_ARM']
print(json.dumps(C_RECORD,allow_nan=False))
sys.exit(rc)
