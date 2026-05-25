import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))


from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Method_LSTM_Generation import Method_LSTM_Generation
from local_code.stage_1_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Setting_Generation import Setting_Generation
from local_code.stage_4_code.Evaluate_Accuracy import Evaluate_Accuracy
import numpy as np
import torch

#---- Multi-Layer Perceptron script ----
if 1:
    #---- parameter section -------------------------------
    np.random.seed(2)
    torch.manual_seed(2)
    #------------------------------------------------------

    # ---- objection initialization setction ---------------
    data_obj = Dataset_Loader_Generation('Stage 4 Text Generation', '')
    data_obj.dataset_source_folder_path = 'data/stage_4_data/stage_4_data/text_generation/'
    data_obj.dataset_source_file_name = 'data'

    method_obj = Method_LSTM_Generation('RNN for Text Generation', '')

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = 'result/stage_4_result/LSTM_Generation_'
    result_obj.result_destination_file_name = 'generation_result'

    #setting_obj = Setting_KFold_CV('k fold cross validation', '')
    setting_obj = Setting_Generation('generation setting', '')
    # in_Test_Split('train test split', '')

    evaluate_obj = Evaluate_Accuracy('metrics', '')
    # ------------------------------------------------------

    # ---- running section ---------------------------------
    print('************ Start ************')
    setting_obj.prepare(data_obj, data_obj, method_obj, result_obj, evaluate_obj)
    #setting_obj.print_setup_summary()
    mean_score, std_score = setting_obj.load_run_save_evaluate()
    print("generation finished...")
    print('************ Generated Jokes ************')
    print("Generated Joke 1: ", mean_score['generated_1'])
    print("Generated Joke 2: ", mean_score['generated_2'])
    print("Generated Joke 3: ", mean_score['generated_3'])
    print('************ Finish ************')
    # ------------------------------------------------------
    

    