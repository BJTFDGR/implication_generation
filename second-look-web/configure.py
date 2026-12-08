"""Configure local Muse weights and the Light/Fusion PEFT reviewers."""
import argparse
import json
from pathlib import Path
from check_setup import ROOT,model_path,validate_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-model')
    parser.add_argument('--base-model')
    parser.add_argument('--light-adapter')
    parser.add_argument('--fusion-adapter')
    parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    path=ROOT/'assistant_config.json'
    config=json.loads(path.read_text())
    if args.gpu is not None:
        if args.gpu<0:parser.error('GPU index must be nonnegative.')
        config['gpu_index']=args.gpu
    if args.main_model:config['main_model']['checkpoint']=str(model_path(args.main_model))
    if args.base_model:config['review_model']['base_checkpoint']=str(model_path(args.base_model))
    for mode,value in [('light',args.light_adapter),('fusion',args.fusion_adapter)]:
        if value:config['review_model']['adapters'][mode]['checkpoint']=str(model_path(value))
    config['main_model']['device']='cuda:0'
    config['review_model']['device']='cuda:0'
    try:validate_config(config)
    except (ValueError,OSError,KeyError) as exc:parser.error(str(exc))
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(config,indent=2)+'\n')
    temporary.replace(path)
    print('Saved',path,'for physical GPU',config['gpu_index'])
    print('Restart the backend to apply configuration changes.')


if __name__=='__main__':main()
