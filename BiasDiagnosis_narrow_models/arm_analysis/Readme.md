To run the analysis for face verification and face parsing:

Add the following files:
- Add file containing fHIBE face annotations ("data/processed/fhibe_face_crop_align/fhibe_face_crop_align.csv") to the current folder :data/raw/fhibe_face_crop_align.csv.csv

- For face parsing, add model predictions (/results/face_parsing/fhibe_face_crop_align/dml_csr/results_f1.json) as computed using the Utility code for face parsing at data/raw/fp/results_f1.json (format of file: it is a dictionary containing F-1 values, where KEY = (complete path); VALUE = dictionary of class wise F-1 scores) OR update the path in /config/config_fp.yaml for "json_file_path"

- For face verification,
	1. Add the protocol file available along with the metadata shared using Gdrive (fhibe-nature-data-sharing-1/data/protocol/allfhibe_allgenimposter.txt) at "data/protocol/allfhibe_allgenimposter.txt" 

		Format of file: Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair) Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair) ... Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair
        
	2. add model outputs (model_outputs.json) at "data/raw/fv/arcface/model_outputs.json" OR update the path in /config/config_fv.yaml for "json_file_path"

		format of the file: dictionary of dictionaries, where the KEY = "image file path"; VALUE = dictionary containing: (KEY1= 'detections', VALUE1 = model output as vector of len=512; KEY2= 'img_filepath', VALUE2 = image file path )

-----------------------------------------------------------------------------------------


For face parsing: Run main_fp.ipynb, results will be displayed, and attribute wise results will be saved in the results folder

For face verification: Run main_fv.ipynb, results will be displayed, and attribute wise results will be saved in the results folder

The same can be done for other tasks as well, by modifying the face parsing input file.


Setup:
 If not done already:
1. Download and install poetry
2. In termminal, run "poetry lock" 
3. Run "poetry install"
4. Install ARM library using the command: pip install mlxtend
5. Run jupyter notebook, and select the kernel for poetry in Jupyter
6. Run the desired jupyter notebook

If poetry setup already done:
1. Initialize poetry environment (poetry shell)
2. To initiate jupyter notebook: poetry run jupyter notebook



