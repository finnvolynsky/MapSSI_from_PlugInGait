import pandas as pd
import numpy as np

# -----------------------------
# Rotation helpers
# -----------------------------
def Rx(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])

def Ry(b):
    cb, sb = np.cos(b), np.sin(b)
    return np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])

def Rz(c):
    cc, sc = np.cos(c), np.sin(c)
    return np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])

def cardan_XYZ_matrix(alpha, beta, gamma):
    return Rx(alpha) @ Ry(beta) @ Rz(gamma)

# -----------------------------
# Shin angle computation
# -----------------------------
def compute_shin_inclinations(pelvis, hip, knee):
    deg2rad = np.pi / 180.0
    N = len(pelvis["X"])

    shin_from_vertical_deg = np.zeros(N)
    shin_sagittal_deg = np.zeros(N)

    for i in range(N):
        R_pel = cardan_XYZ_matrix(pelvis["X"][i]*deg2rad,
                                  pelvis["Y"][i]*deg2rad,
                                  pelvis["Z"][i]*deg2rad)

        R_fem_rel = cardan_XYZ_matrix(hip["X"][i]*deg2rad,
                                      hip["Y"][i]*deg2rad,
                                      hip["Z"][i]*deg2rad)

        R_tib_rel = cardan_XYZ_matrix(knee["X"][i]*deg2rad,
                                      knee["Y"][i]*deg2rad,
                                      knee["Z"][i]*deg2rad)

        R_tib_global = R_pel @ R_fem_rel @ R_tib_rel

        # tibia long axis assumed to be local Y
        v_local = np.array([0., 1., 0.])
        v_global = R_tib_global @ v_local
        vx, vy, vz = v_global

        norm = np.linalg.norm(v_global)
        cos_theta = np.clip(vz / norm, -1.0, 1.0)
        shin_from_vertical = np.arccos(cos_theta)
        shin_sagittal = np.arctan2(vy, vz)

        shin_from_vertical_deg[i] = np.degrees(shin_from_vertical)
        shin_sagittal_deg[i] = np.degrees(shin_sagittal) + 180

    return np.round(shin_from_vertical_deg, 4), np.round(shin_sagittal_deg, 4)

# -----------------------------
# Main: read CSV and extract
# -----------------------------
def process_csv(filename, output_csv="shin_angles.csv"):
    df = pd.read_csv(filename)

    # Pivot so we get one row per (Participant,Sprint,Frame,Joint)
    wide = df.pivot_table(index=["Participant","Sprint","Frame","Joint"],
                          columns="Plane", values="Angle").reset_index()

    # Get unique frames (one row per frame)
    frames = wide[["Participant","Sprint","Frame"]].drop_duplicates().reset_index(drop=True)

    shin_vert_all = []
    shin_sag_all = []

    # Loop over frames
    for _, row in frames.iterrows():
        p, s, f = row["Participant"], row["Sprint"], row["Frame"]

        # extract angles for pelvis, hip, knee
        def get_angles(joint):
            vals = wide[(wide["Participant"]==p) &
                        (wide["Sprint"]==s) &
                        (wide["Frame"]==f) &
                        (wide["Joint"]==joint)]
            return {axis: vals[axis].values[0] for axis in ["X","Y","Z"]}

        pelvis = get_angles("Pelvis")
        hip    = get_angles("Stance_hip")
        knee   = get_angles("Stance_knee")

        sv, ss = compute_shin_inclinations(
            {"X":[pelvis["X"]],"Y":[pelvis["Y"]],"Z":[pelvis["Z"]]},
            {"X":[hip["X"]],"Y":[hip["Y"]],"Z":[hip["Z"]]},
            {"X":[knee["X"]],"Y":[knee["Y"]],"Z":[knee["Z"]]}
        )
        shin_vert_all.append(sv[0])
        shin_sag_all.append(ss[0])

    # Build final dataframe
    out_df = frames.copy()
    out_df["Shin_FromVertical_deg"] = shin_vert_all
    out_df["Shin_SagittalInclination_deg"] = shin_sag_all

    out_df.to_csv(output_csv, index=False)
    return out_df

# Example usage
results = process_csv(r"C:\Users\mtgdi\Downloads\kinematic_data_raw.csv", "shin_angles.csv")
print(results.head())
