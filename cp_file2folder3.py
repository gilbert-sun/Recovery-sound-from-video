import os, glob
import argparse
import shutil
if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("--input_folder", default="/home/gilbert11/Documents/mimii_evaluation_GUI/runs/detect/predict55/", help="input資料夾")
	ap.add_argument("--input_folder2", default="/media/gilbert11/1Tssd/output_aug_rot4/", help="input資料夾2")
	ap.add_argument("--output_folder", default="/home/gilbert11/Documents/mimii_evaluation_GUI/runs/detect/", help="output資料夾")
	#	ap.add_argument("--output_folder",
	#	default="/home/k900/Documents/ultralytics/runs/detect/predict13/vis_gt_matched1_0.5", help="output資料夾")
	args = ap.parse_args()
	input_folder = args.input_folder
	input_folder2 = args.input_folder2	
	output_folder =  args.output_folder
	if not os.path.exists(output_folder):
		os.makedirs(output_folder, exist_ok=True)
	total_test_gray_name = glob.glob (os.path.join(args.input_folder,"*.jpg"))
	#print("---total_test_gray_name---------> " ,len(total_test_gray_name),  total_test_gray_name[:3])
	count = 0
	for img_path1 in total_test_gray_name:

		img_path1_1 = os.path.join(input_folder2,os.path.basename(img_path1).split(".")[0]+"_gray.png")
		img_path2_1 = os.path.join(input_folder2,os.path.basename(img_path1).split(".")[0]+"_postKOH.png")
		shutil.copy(img_path1_1, os.path.join(output_folder, os.path.basename(img_path1_1).split(".")[0]+".jpg"))
		shutil.copy(img_path2_1, os.path.join(output_folder, os.path.basename(img_path2_1).split(".")[0]+".jpg" ))
		#print("---gray---------> " ,img_path1_1 )
		#print("---gray3---------> " ,img_path2_1)


	
	 
