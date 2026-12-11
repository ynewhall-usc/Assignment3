# Assignment3
Github containing the code I ran for assignment 3

#environment.lock.yml
environment lock is the yml file containing all the packages I loaded during conda to reproduce my code.

###

First I gitcloned IStar to get most of its files and the scripts it ran on.
https://github.com/daviddaiweizhang/istar


I then had to run the following
mkdir -p checkpoints

curl -fL -o checkpoints/vit256_small_dino.pth "https://huggingface.co/lanyu1/dcpbst-image-pth/resolve/main/vit256_small_dino.pth"

curl -fL -o checkpoints/vit4k_xs_dino.pth https://huggingface.co/lanyu1/dcpbst-image-pth/resolve/main/vit4k_xs_dino.pth"

This got the proper training weights into the iStar checkpoints folder
I then ran my file	make_all_files.sh that points to the istar dir with the proper checkpoints.
It then creates submit_pipeline.sh and setup_xenium_paper_run.py

You then run submit_pipeline.sh and it runs.
The graphs will be in comparison plot in the dir you ran from.


#make_all_files.sh sub commands
Creates submit_pipeline.sh and setup_xenium_paper_run.py

#Running submit_pipeline.sh runs and creates
submit_cpu_run.sbatch and submit_gpu_run.sbatch

Running submit_cpu_run.sbatch
  runs setup_xenium_paper_run.py
    This downloads the 10x xenium breast dataset.
    It bins transcripts into pseudo-visium spots
    It then Then crops a 600x600 image

Running submit_gpu_run.sbatch #dependent on submit_cpu_run.sbatch.
  recale.py-scales the histology image
  preprocess.py- preprocesses the image
  extract-features.py- uses the dino to extract features
  impute.py- impute.py- trains the gpu for a reduced 100 epochs.
  cluster.py- gene embeddings to create the tissue clusters.

  Then plots
    plot_imputed.py-plots the super-resolution gene expression plot
    plot_spots.py-generates spot level gene expression
    plot_paper_comparison- plots the box of subset that was used to run analysis.


