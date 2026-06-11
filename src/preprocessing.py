AGE_MAPPING = {
    "[0-10)": 0,
    "[10-20)": 1,
    "[20-30)": 2,
    "[30-40)": 3,
    "[40-50)": 4,
    "[50-60)": 5,
    "[60-70)": 6,
    "[70-80)": 7,
    "[80-90)": 8,
    "[90-100)": 9,
}

GENDER_MAPPING = {
    "Female": 0,
    "Male": 1,
    "Unknown/Invalid": 2,
}

MEDICATION_MAPPING = {
    "No": 0,
    "Steady": 1,
    "Up": 2,
    "Down": 3,
}

BINARY_MAPPING = {
    "No": 0,
    "Yes": 1,
}

CHANGE_MAPPING = {
    "Ch": 0,
    "No": 1,
}

FEATURE_DEFAULTS = {
    "race": 2,
    "gender": 0,
    "age": 7,
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 4,
    "medical_specialty": 71,
    "num_lab_procedures": 43,
    "num_procedures": 1,
    "num_medications": 16,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "diag_1": 276,
    "diag_2": 133,
    "diag_3": 86,
    "number_diagnoses": 8,
    "metformin": 0,
    "repaglinide": 0,
    "nateglinide": 0,
    "chlorpropamide": 0,
    "glimepiride": 0,
    "acetohexamide": 0,
    "glipizide": 0,
    "glyburide": 0,
    "tolbutamide": 0,
    "pioglitazone": 0,
    "rosiglitazone": 0,
    "acarbose": 0,
    "miglitol": 0,
    "troglitazone": 0,
    "tolazamide": 0,
    "insulin": 0,
    "glyburide-metformin": 0,
    "glipizide-metformin": 0,
    "glimepiride-pioglitazone": 0,
    "metformin-rosiglitazone": 0,
    "metformin-pioglitazone": 0,
    "change": 1,
    "diabetesMed": 1,
}
