# Assignment3
Github containing the code I ran for assignment 3

#environment.lock.yml
environment lock is the yml file containing all the tools I loaded during conda to reproduce my code.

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
