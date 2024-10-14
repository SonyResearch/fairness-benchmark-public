# Foundation model evaluation 
**[Sony AI Inc.](https://ai.sony)**


This project shares the Poetry environment used in the utility evaluation. Begin by installing and activating the Poetry environment from the utility evaluation directory (the one containing the pyproject.toml file). To replicate the results, run the Jupyter notebooks corresponding to each analysis. 


### CLIP analysis
To replicate the results of the CLIP model, start by running the text and image inference notebooks (CLIP_text_inference.ipynb and CLIP_image_inference.ipynb) to generate the corresponding CLIP text and image embeddings. Then, execute exp_zero_shot.ipynb to obtain zero-shot labels for various queries. Afterward, use the analysis notebooks to recreate the figures presented in the manuscript.



