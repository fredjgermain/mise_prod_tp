conda env create -f environment.yml

conda activate mise_prod_tp

conda env update -f environment.yml

conda deactivate

conda env remove -n <env_name> 