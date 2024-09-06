To run the analysis for face verification and face parsing:

- Add the following files:
  - Add file containing fHIBE face annotations (fhibe_face_crop_align_10k.csv) as :_data/raw/fhibe_face_crop_align_10k.csv_
  - For face parsing:
    - Add model predictions (fhibe_results_f1.json) as computed using the Utility code for face parsing at _data/raw/fp/fhibe_results_f1.json_ (format of file: it is a dictionary containing F-1 values, where KEY = (complete path); VALUE = dictionary of class wise F-1 scores)
  - For face verification:
    - Add protocol file (allfhibe_allgenimposter.txt) at _"data/protocol/allfhibe_allgenimposter.txt"_
      - Format of file: Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair) Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair) ... Image_name_1 Image_name_2 isSameFlag (1: genuine pair, 0: impostor pair)
    - Add model outputs (model_outputs.json) at _"data/raw/fv/arcface/model_outputs.json"_.
      - Format of the file: dictionary of dictionaries, where the KEY = "image file path"; VALUE = dictionary containing: (KEY1= 'detections', VALUE1 = model output as vector of len=512; KEY2= 'img_filepath', VALUE2 = image file path )

- For face parsing: Run main_fp.ipynb, results will be displayed, and attribute wise results will be saved in the results folder
- For face verification: Run main_fv.ipynb, results will be displayed, and attribute wise results will be saved in the results folder
The same can be done for other tasks as well, by modifying the face parsing input file.

Setup::
1. Download and install poetry
3. In termminal, run poetry lock 
4. Run poetry install
5. Intall ARM library using the command: _pip install mlxtend_
5. Run jupyter notebook, and select the kernel for poetry in Jupyter
6. Run the desired jupyter notebook
