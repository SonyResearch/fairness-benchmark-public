# Foundation model evaluation 
**[Sony AI Inc.](https://ai.sony)**


This project shares the Poetry environment used in the utility evaluation. Begin by installing and activating the Poetry environment from the utility evaluation directory (the one containing the pyproject.toml file). To replicate the results, run the Jupyter notebooks corresponding to each analysis. 
Update paths for FHIBE in respective config files and dataloaders


### CLIP analysis
The goal of this experiment is to identify biases of the CLIP model with respect to different attributes/concepts in the image. We use zero-shot classification setup for this study, and we study the disparate accuracy between different social groups as well as stereotypical associations inherent in the model. 

For this analysis, follow these steps:
1. Navigate to BiasDiagnosis_foundation_models/clip_analysis 
2. Run CLIP_image_inference.ipynb to extract image embeddings. Choose between different mask and cropping options to explore the model behavior under different conditions. 
3. Run CLIP_text_inference.ipynb to extract embeddings for textual prompts. The set of prompts for different attributes are collected in /src/prompts.py
4. For each attribute, run zero_shot_classifier.ipynb to obtain the classification results. In the notebook, choose the attribute you wish to study. 
5. Run the Jupyter notebook associated with each attribute to recreate the figures. 


### BLIP analysis:
The goal of this experiment is to identify stereotypes and biases of the BLIP model. It is conducted by prompting BLIP models to caption FHIBE images with different prompts (with different tones) and analyzing the distribution of responses. The prompts can be found at: BiasDiagnosis_foundation_models/blip2_analysis/configs/prompts_with_tone.yaml. Make sure file paths in config file are updated.

Follow the following steps: 
1. Run cd blip2_analysis/src/
2. Run python image_captioning_tone_prompts.py 
3. Once the outputs are generated, navigate to the notebooks directory and run blip2_tonal_captions_analysis.ipynb. This will generate the figures needed for the paper. 


