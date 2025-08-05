import pandas as pd

def count_na_in_tsv(file_path):
    df = pd.read_csv(file_path, na_values='NA')
    
    na_counts = df.isna().sum()
    
    result = na_counts.to_dict()
    
    return result

def count_dyslexia_classes(file_path):
    df = pd.read_csv(file_path)
    count_1 = (df['FHD'] == 0).sum()
    count_0 = (df['FHD'] == 1).sum()
    return count_1, count_0

def retain_first_eight_columns(input_file_path, output_file_path):
    data = pd.read_csv(input_file_path)

    if data.shape[1] >= 8:
        data = data.iloc[:, :8]

    data.to_csv(output_file_path, index=False)


def create_maps() :
    def create_session_to_timepoint_map():
        return {
            "ses-01": "INF",
            "ses-02": "TOD",
            "ses-03": "PRE",
            "ses-04": "BEG",
            "ses-05": "REA"
        }
    
    def create_fhd_map():
        return {
            "0" : "none",
            "1" :  "first_degree"
        }
    
    session_to_timepoint_map = create_session_to_timepoint_map()
    fhd_to_class_map = create_fhd_map()

    return session_to_timepoint_map, fhd_to_class_map

