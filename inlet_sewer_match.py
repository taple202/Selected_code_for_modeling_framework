import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

warnings.filterwarnings("ignore")


# =========================================================
# 1. 参数设置
# =========================================================

PATHS = {
    "drainage_txt": r"C:/Users/lenovo/Desktop/drainage.txt",##管网节点坐标
    "drainage_feat": r"C:/Users/lenovo/Desktop/2025winter/newroad/2-18drainage_feat.xlsx",##管道属性
    "conduit": r"C:/Users/lenovo/Desktop/2025winter/newroad/conduit.xlsx",##路网拓扑结构
    "node": r"G:/NewFolder/newjunction_with_gaussian_elevation.xlsx",##路网节点高程
    "elevation": r"H:/sewerele.xlsx",#管网节点高程
    "output": r"G:/NewFolder/newoutlet_newmatch.xlsx",#雨水口输出
}

INLET_SPACING = 50


# =========================================================
# 2. 读取并筛选雨水口 / 检查井点
# =========================================================

def load_manhole_points(drainage_txt, drainage_feat):
    drainage = pd.read_table(
        drainage_txt,
        header=None,
        names=["node_id", "x", "y"],
        sep=r"\s+"
    )

    drainage["node_id"] = drainage["node_id"].astype(str)

    feat = pd.read_excel(drainage_feat, header=0)
    feat["part_code"] = feat["part_code"].astype(str)

    manhole = pd.merge(
        drainage,
        feat,
        left_on="node_id",
        right_on="part_code",
        how="left"
    )

    for i in range(manhole.shape[0]):
        node_name = str(manhole.loc[i, "node_id"]).upper()

        if pd.isna(manhole.loc[i, "category"]):
            if "YS" in node_name:
                manhole.loc[i, "category"] = "YS"
                manhole.loc[i, "part_code"] = "YS"
            elif "HL" in node_name:
                manhole.loc[i, "category"] = "HL"
                manhole.loc[i, "part_code"] = "HL"

    manhole["category"] = manhole["category"].fillna("WS")

    manhole = manhole[manhole["category"].isin(["YS", "HS"])].copy()

    manhole = manhole[["node_id", "x", "y"]]

    return manhole.reset_index(drop=True)


# =========================================================
# 3. 读取道路 link 与 node
# =========================================================

def load_road_data(conduit_path, node_path):
    conduit_df = pd.read_excel(conduit_path, header=0)
    node_df = pd.read_excel(node_path, header=0).iloc[:, :4]

    return conduit_df, node_df


# =========================================================
# 4. 计算 link 代表高程和搜索半径
# =========================================================

def build_link_midpoints(conduit_df, node_df):
    link = conduit_df.iloc[:, :4].copy()

    start_df = pd.merge(
        link,
        node_df,
        left_on="start_node_id",
        right_on="node_id",
        how="left"
    )

    end_df = pd.merge(
        link,
        node_df,
        left_on="end_node_id",
        right_on="node_id",
        how="left"
    )

    n = len(conduit_df)

    mid_points = np.zeros((n, 2))
    link_height = np.zeros(n)
    search_radius = np.zeros(n)

    for i in range(n):
        start_x = start_df.iloc[i, 5]
        start_y = start_df.iloc[i, 6]
        start_z = start_df.iloc[i, 7]

        end_x = end_df.iloc[i, 5]
        end_y = end_df.iloc[i, 6]
        end_z = end_df.iloc[i, 7]

        link_length = conduit_df.iloc[i, 3]

        mid_points[i, 0] = (start_x + end_x) / 2
        mid_points[i, 1] = (start_y + end_y) / 2
        link_height[i] = (start_z + end_z) / 2
        search_radius[i] = link_length / 2

    return mid_points, link_height, search_radius


# =========================================================
# 5. 搜索半径内所有候选雨水口
# =========================================================

def find_candidate_points_with_radius(link_points, inlet_points, search_radius):
    tree = KDTree(inlet_points)

    candidate_indices, candidate_distances = tree.query_radius(
        link_points,
        r=search_radius,
        return_distance=True,
        sort_results=True
    )

    return candidate_indices, candidate_distances


# =========================================================
# 6. 根据重力原则筛选最终匹配
# =========================================================

def build_inlet_match_table(
    conduit_df,
    manhole_df,
    link_height,
    candidate_indices,
    candidate_distances,
    elevation_df,
    inlet_spacing=50
):
    results = []

    no_candidate_count = 0
    no_elevation_count = 0
    invalid_height_count = 0
    no_valid_match_count = 0

    elevation_df["id"] = elevation_df["id"].astype(str)

    for i, inlet_idx_list in enumerate(candidate_indices):

        conduit_id = conduit_df.iloc[i, 0]
        link_length = conduit_df.iloc[i, 3]

        if len(inlet_idx_list) == 0:
            no_candidate_count += 1
            continue

        matched = False

        for order, inlet_idx in enumerate(inlet_idx_list):

            inlet_node = str(manhole_df.iloc[inlet_idx, 0])
            distance = candidate_distances[i][order]

            ele_row = elevation_df[elevation_df["id"] == inlet_node]

            if ele_row.empty:
                no_elevation_count += 1
                continue

            inlet_elevation = float(ele_row["elevation"].iloc[0])
            placement = link_height[i] - inlet_elevation

            # 如果不满足高程原则，则继续检查次近邻
            if placement < 0:
                invalid_height_count += 1
                continue

            inlet_num = max(int(link_length // inlet_spacing), 1)

            results.append({
                "conduit": conduit_id,
                "inlet": "S1",
                "node": inlet_node,
                "num": inlet_num,
                "c1": 0,
                "c2": 0,
                "c3": 0,
                "c4": 0,
                "placement": placement,
                "distance": distance,
                "candidate_order": order + 1
            })

            matched = True
            break

        if not matched:
            no_valid_match_count += 1
            print(f"未找到满足高程原则的雨水口: {conduit_id}")

    inlet_use_df = pd.DataFrame(results)

    stats = {
        "无候选雨水口的道路数": no_candidate_count,
        "候选点无高程数据次数": no_elevation_count,
        "因高程不合理跳过次数": invalid_height_count,
        "最终无有效匹配道路数": no_valid_match_count,
        "成功匹配道路数": inlet_use_df.shape[0],
    }

    return inlet_use_df, stats


# =========================================================
# 7. 主程序
# =========================================================

def main():

    manhole_df = load_manhole_points(
        PATHS["drainage_txt"],
        PATHS["drainage_feat"]
    )

    conduit_df, node_df = load_road_data(
        PATHS["conduit"],
        PATHS["node"]
    )

    mid_points, link_height, search_radius = build_link_midpoints(
        conduit_df,
        node_df
    )

    inlet_points = manhole_df[["x", "y"]].values

    candidate_indices, candidate_distances = find_candidate_points_with_radius(
        mid_points,
        inlet_points,
        search_radius
    )

    elevation_df = pd.read_excel(PATHS["elevation"], header=0)

    inlet_use_df, stats = build_inlet_match_table(
        conduit_df=conduit_df,
        manhole_df=manhole_df,
        link_height=link_height,
        candidate_indices=candidate_indices,
        candidate_distances=candidate_distances,
        elevation_df=elevation_df,
        inlet_spacing=INLET_SPACING
    )

    
    for key, value in stats.items():
        print(f"{key}: {value}")

    output_path = Path(PATHS["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    inlet_use_df.to_excel(
        output_path,
        index=False,
        engine="openpyxl"
    )

    print(f"结果已输出至: {output_path}")
    return inlet_use_df


if __name__ == "__main__":
    inlet_use_df=main()
