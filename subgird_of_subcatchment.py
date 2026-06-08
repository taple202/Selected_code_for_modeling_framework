import pandas as pd
from sklearn.neighbors import KDTree
import numpy as np
from pyproj import Proj, transform
import copy
import warnings

# 忽略所有警告
def polygon_spilt(landuse_df,buffey,area):
    """
        计算不同土地利用类型的面积比例。

        参数:
        landuse_df: 包含土地利用数据的 DataFrame。
        buffey: 缓冲因子，用于计算屋顶面积不流入雨水管的比例。

        返回:
        s_rtop: 屋顶面积的非缓冲部分。
        s_rtog: 屋顶与草地面积的缓冲部分。
        s_rtos: 屋顶与街道面积的缓冲部分。
        s_street:街道比例
        s_grass:草地比例
        s_rood:屋顶比例
        """
    flag7=np.array([])
    for i in range(landuse_df.shape[0]):
        l1=(landuse_df.iloc[i,10]+landuse_df.iloc[i,9])/area.iloc[landuse_df.iloc[i,12],3]/10000
        flag7=np.append(flag7,l1)

    s_total=np.array(landuse_df.iloc[:,2:11].sum(axis=1))
    s_street=np.array(landuse_df.iloc[:,2]+landuse_df.iloc[:,5])/s_total
    s_grass = np.array(landuse_df.iloc[:, [3, 4, 6, 7]].sum(axis=1))/s_total
    s_roof=np.array(landuse_df.iloc[:,8]+0.5*landuse_df.iloc[:,9])/s_total
    s_rtop=(1-buffey)*s_roof
    s_rtog=buffey*s_roof*s_grass
    s_rtos=buffey*s_roof*s_street
    s_road=np.array(landuse_df.iloc[:,10]+0.5*landuse_df.iloc[:,9])/s_total
    polygon_id=np.array(landuse_df.iloc[:,1])

    result_df = pd.DataFrame({
        'polygon_id': polygon_id,
        's_street': s_street,
        's_grass': s_grass,
        's_rtop': s_rtop,
        's_rtog': s_rtog,
        's_rtos': s_rtos,
        'flag2':np.sign(s_roof),
        'flag3': np.sign(s_street),
        'flag4': np.sign(s_grass),
        'flag5':np.sign(1-s_roof),
        'newroad':s_road,
        'flag6':np.sign(s_road),
        'flag7':flag7
    })
    return result_df
def r_g_s(center,spilt,sub1,sub2,manhole,r_slope,c1,c2,c3):
    column_names1 = c1
    column_names2=c2
    column_polygon=['polygon_id', 'x','y']

    ##rtop
    row1=[f'{sub1.iloc[0,0]}_rtop',sub1.iloc[0,1],sub1.iloc[0,2],sub1.iloc[0,3]*spilt.iloc[0,3],100,sub1.iloc[0,5]*(np.sqrt(spilt.iloc[0,3])+(1-np.sqrt(spilt.iloc[0,3]))*c3),r_slope,0]
    row2=[f'{sub1.iloc[0,0]}_rtop',sub2.iloc[0,1],sub2.iloc[0,2],0,0,0,sub2.iloc[0,6]]
    row3=[f'{sub1.iloc[0,0]}_rtop',center.iloc[0,1]-0.5*center.iloc[0,3],center.iloc[0,2]-0.5*center.iloc[0,3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.DataFrame([row1], columns=column_names1)
    new_sub2_df = pd.DataFrame([row2], columns=column_names2)
    new_polygon_df=pd.DataFrame([row3],columns=column_polygon)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    ##street
    row1=[f'{sub1.iloc[0,0]}_grey',sub1.iloc[0,1],manhole.iloc[0,1],sub1.iloc[0,3]*spilt.iloc[0,1],100,sub1.iloc[0,5]*(np.sqrt(spilt.iloc[0,1])+(1-np.sqrt(spilt.iloc[0,1]))*c3),sub1.iloc[0,6],0]
    row2=[f'{sub1.iloc[0,0]}_grey',sub2.iloc[0,1],sub2.iloc[0,2],sub2.iloc[0,3],sub2.iloc[0,4],sub2.iloc[0,5],sub2.iloc[0,6]]
    row3=[f'{sub1.iloc[0,0]}_grey',center.iloc[0,1]-0.1*center.iloc[0,3],center.iloc[0,2]-0.5*center.iloc[0,3]]
    row4 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] -0.1 * center.iloc[0, 3],center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] +0.3* center.iloc[0, 3],
            center.iloc[0, 2] -0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    ##rtos
    row1 = [f'{sub1.iloc[0, 0]}_rtos', sub1.iloc[0, 1],f'{sub1.iloc[0,0]}_grey', sub1.iloc[0, 3] * spilt.iloc[0, 5], 100,
            sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,5])+(1-np.sqrt(spilt.iloc[0,5]))*c3), r_slope, 0]
    row2 = [f'{sub1.iloc[0, 0]}_rtos', sub2.iloc[0, 1], sub2.iloc[0, 2], 0, 0, 0, sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    ##grass
    row1 = [f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 1], f'{sub1.iloc[0, 0]}_grey', sub1.iloc[0, 3] * spilt.iloc[0, 2], 0,
            sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,2])+(1-np.sqrt(spilt.iloc[0,2]))*c3), sub1.iloc[0, 6], 0]
    row2 = [f'{sub1.iloc[0, 0]}_green', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
            sub2.iloc[0, 5], sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    ##rtog
    row1 = [f'{sub1.iloc[0, 0]}_rtog', sub1.iloc[0, 1], f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 3] * spilt.iloc[0, 4],
            100,sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,4])+(1-np.sqrt(spilt.iloc[0,4]))*c3), r_slope, 0]
    row2 = [f'{sub1.iloc[0, 0]}_rtog', sub2.iloc[0, 1], sub2.iloc[0, 2], 0, 0, 0, sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] +0.3 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.3 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    return new_sub1_df,new_sub2_df,new_polygon_df

def r_s(center,spilt,sub1,sub2,manhole,r_slope,c1,c2,c3):
    column_names1 = c1
    column_names2=c2
    column_polygon=['polygon_id', 'x','y']
    ##rtop
    row1=[f'{sub1.iloc[0,0]}_rtop',sub1.iloc[0,1],sub1.iloc[0,2],sub1.iloc[0,3]*spilt.iloc[0,3],100,sub1.iloc[0,5]*(np.sqrt(spilt.iloc[0,3])+(1-np.sqrt(spilt.iloc[0,3]))*c3),r_slope,0]
    row2=[f'{sub1.iloc[0,0]}_rtop',sub2.iloc[0,1],sub2.iloc[0,2],0,0,0,sub2.iloc[0,6]]
    row3=[f'{sub1.iloc[0,0]}_rtop',center.iloc[0,1]-0.5*center.iloc[0,3],center.iloc[0,2]-0.5*center.iloc[0,3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.DataFrame([row1], columns=column_names1)
    new_sub2_df = pd.DataFrame([row2], columns=column_names2)
    new_polygon_df=pd.DataFrame([row3],columns=column_polygon)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    ##street
    row1=[f'{sub1.iloc[0,0]}_grey',sub1.iloc[0,1],manhole.iloc[0,1],sub1.iloc[0,3]*spilt.iloc[0,1],100,sub1.iloc[0,5]*(np.sqrt(spilt.iloc[0,1])+(1-np.sqrt(spilt.iloc[0,1]))*c3),sub1.iloc[0,6],0]
    row2=[f'{sub1.iloc[0,0]}_grey',sub2.iloc[0,1],sub2.iloc[0,2],sub2.iloc[0,3],sub2.iloc[0,4],sub2.iloc[0,5],sub2.iloc[0,6]]
    row3=[f'{sub1.iloc[0,0]}_grey',center.iloc[0,1]-0.1*center.iloc[0,3],center.iloc[0,2]-0.5*center.iloc[0,3]]
    row4 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] -0.1 * center.iloc[0, 3],center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] +0.3 * center.iloc[0, 3],
            center.iloc[0, 2] -0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    ##rtos
    row1 = [f'{sub1.iloc[0, 0]}_rtos', sub1.iloc[0, 1],f'{sub1.iloc[0,0]}_grey', sub1.iloc[0, 3] * spilt.iloc[0, 5], 100,
            sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,5])+(1-np.sqrt(spilt.iloc[0,5]))*c3), r_slope, 0]
    row2 = [f'{sub1.iloc[0, 0]}_rtos', sub2.iloc[0, 1], sub2.iloc[0, 2], 0, 0, 0, sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtos', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)


    return new_sub1_df,new_sub2_df,new_polygon_df

def r_g(center,spilt,sub1,sub2,manhole,r_slope,c1,c2,c3):
    column_names1 = c1
    column_names2=c2
    column_polygon=['polygon_id', 'x','y']
    ##rtop
    row1=[f'{sub1.iloc[0,0]}_rtop',sub1.iloc[0,1],sub1.iloc[0,2],sub1.iloc[0,3]*spilt.iloc[0,3],100,sub1.iloc[0,5]*(np.sqrt(spilt.iloc[0,3])+(1-np.sqrt(spilt.iloc[0,3]))*c3),r_slope,0]
    row2=[f'{sub1.iloc[0,0]}_rtop',sub2.iloc[0,1],sub2.iloc[0,2],0,0,0,sub2.iloc[0,6]]
    row3=[f'{sub1.iloc[0,0]}_rtop',center.iloc[0,1]-0.5*center.iloc[0,3],center.iloc[0,2]-0.5*center.iloc[0,3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.3 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtop', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.DataFrame([row1], columns=column_names1)
    new_sub2_df = pd.DataFrame([row2], columns=column_names2)
    new_polygon_df=pd.DataFrame([row3],columns=column_polygon)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    ##grass
    row1 = [f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 1], manhole.iloc[0,1], sub1.iloc[0, 3] * spilt.iloc[0, 2], 0,
            sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,2])+(1-np.sqrt(spilt.iloc[0,2]))*c3), sub1.iloc[0, 6], 0]
    row2 = [f'{sub1.iloc[0, 0]}_green', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
            sub2.iloc[0, 5], sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    ##rtog
    row1 = [f'{sub1.iloc[0, 0]}_rtog', sub1.iloc[0, 1], f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 3] * spilt.iloc[0, 4],
            100,sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,4])+(1-np.sqrt(spilt.iloc[0,4]))*c3), r_slope, 0]
    row2 = [f'{sub1.iloc[0, 0]}_rtog', sub2.iloc[0, 1], sub2.iloc[0, 2], 0, 0, 0, sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] +0.3 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.5 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_rtog', center.iloc[0, 1] - 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] + 0.3 * center.iloc[0, 3]]
    new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
    new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    return new_sub1_df,new_sub2_df,new_polygon_df
def newroad(center,spilt,sub1,sub2,manhole,road_slope,c1,c2,c3):
    column_names1 = c1
    column_names2 = c2
    column_polygon = ['polygon_id', 'x', 'y']
    ##road
    row1 = [f'{sub1.iloc[0, 0]}_road', sub1.iloc[0, 1], manhole.iloc[0,1], sub1.iloc[0, 3] * spilt.iloc[0, 10], 100,
            sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0,10])+(1-np.sqrt(spilt.iloc[0,10]))*c3), road_slope, 0]
    row2 = [f'{sub1.iloc[0, 0]}_road', sub2.iloc[0, 1], sub2.iloc[0, 2], 0, 0, 0, sub2.iloc[0, 6]]
    row3 = [f'{sub1.iloc[0, 0]}_road', center.iloc[0, 1] +0.4 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
    row4 = [f'{sub1.iloc[0, 0]}_road', center.iloc[0, 1] +0.4 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row5 = [f'{sub1.iloc[0, 0]}_road', center.iloc[0, 1] +0.5 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
    row6 = [f'{sub1.iloc[0, 0]}_road', center.iloc[0, 1] +0.5 * center.iloc[0, 3],
            center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
    new_sub1_df = pd.DataFrame([row1], columns=column_names1)
    new_sub2_df = pd.DataFrame([row2], columns=column_names2)
    new_polygon_df = pd.DataFrame([row3], columns=column_polygon)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
    new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    return new_sub1_df, new_sub2_df, new_polygon_df
def others(center,spilt,sub1,sub2,manhole,c1,c2,c3):
    column_names1 = c1
    column_names2=c2
    column_polygon=['polygon_id', 'x','y']
    if (spilt.iloc[0,1]==0):
        ##grass
        row1 = [f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 1], manhole.iloc[0,1], sub1.iloc[0, 3] * spilt.iloc[0, 2], 0,
            sub1.iloc[0, 5] * (np.abs(spilt.iloc[0,2])+(1-np.abs(spilt.iloc[0,2]))*c3), sub1.iloc[0, 6], 0]
        row2 = [f'{sub1.iloc[0, 0]}_green', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
            sub2.iloc[0, 5], sub2.iloc[0, 6]]
        row3 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
        row4 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
        row5 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.5 * center.iloc[0, 3]]
        row6 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
            center.iloc[0, 2] +0.1 * center.iloc[0, 3]]
        new_sub1_df = pd.DataFrame([row1], columns=column_names1)
        new_sub2_df = pd.DataFrame([row2], columns=column_names2)
        new_polygon_df=pd.DataFrame([row3],columns=column_polygon)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
    elif (spilt.iloc[0,2]==0):
        ##street
        row1 = [f'{sub1.iloc[0, 0]}_grey', sub1.iloc[0, 1], manhole.iloc[0, 1], sub1.iloc[0, 3] * spilt.iloc[0, 1], 100,
                sub1.iloc[0, 5] * (np.abs(spilt.iloc[0, 1]) + (1 - np.abs(spilt.iloc[0, 1])) * c3), sub1.iloc[0, 6],
                0]
        row2 = [f'{sub1.iloc[0, 0]}_grey', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
                sub2.iloc[0, 5], sub2.iloc[0, 6]]
        row3 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
        row4 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
        row5 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
        row6 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
        new_sub1_df = pd.DataFrame([row1], columns=column_names1)
        new_sub2_df = pd.DataFrame([row2], columns=column_names2)
        new_polygon_df = pd.DataFrame([row3], columns=column_polygon)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    else:
        row1 = [f'{sub1.iloc[0, 0]}_grey', sub1.iloc[0, 1], manhole.iloc[0, 1], sub1.iloc[0, 3] * spilt.iloc[0, 1], 100,
                sub1.iloc[0, 5] * (np.abs(spilt.iloc[0, 1]) + (1 - np.abs(spilt.iloc[0, 1])) * c3), sub1.iloc[0, 6],
                0]
        row2 = [f'{sub1.iloc[0, 0]}_grey', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
                sub2.iloc[0, 5], sub2.iloc[0, 6]]
        row3 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
        row4 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
        row5 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.1 * center.iloc[0, 3]]
        row6 = [f'{sub1.iloc[0, 0]}_grey', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] - 0.5 * center.iloc[0, 3]]
        new_sub1_df = pd.DataFrame([row1], columns=column_names1)
        new_sub2_df = pd.DataFrame([row2], columns=column_names2)
        new_polygon_df = pd.DataFrame([row3], columns=column_polygon)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
        row1 = [f'{sub1.iloc[0, 0]}_green', sub1.iloc[0, 1], f'{sub1.iloc[0, 0]}_grey',
                sub1.iloc[0, 3] * spilt.iloc[0, 2], 0,
                sub1.iloc[0, 5] * (np.sqrt(spilt.iloc[0, 2]) + (1 - np.sqrt(spilt.iloc[0, 2])) * c3), sub1.iloc[0, 6],
                0]
        row2 = [f'{sub1.iloc[0, 0]}_green', sub2.iloc[0, 1], sub2.iloc[0, 2], sub2.iloc[0, 3], sub2.iloc[0, 4],
                sub2.iloc[0, 5], sub2.iloc[0, 6]]
        row3 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] + 0.1 * center.iloc[0, 3]]
        row4 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] - 0.1 * center.iloc[0, 3],
                center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
        row5 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] + 0.5 * center.iloc[0, 3]]
        row6 = [f'{sub1.iloc[0, 0]}_green', center.iloc[0, 1] + 0.3 * center.iloc[0, 3],
                center.iloc[0, 2] + 0.1 * center.iloc[0, 3]]
        new_sub1_df = pd.concat([new_sub1_df, pd.DataFrame([row1], columns=column_names1)], ignore_index=True)
        new_sub2_df = pd.concat([new_sub2_df, pd.DataFrame([row2], columns=column_names2)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row4], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row5], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row6], columns=column_polygon)], ignore_index=True)
        new_polygon_df = pd.concat([new_polygon_df, pd.DataFrame([row3], columns=column_polygon)], ignore_index=True)

    return new_sub1_df,new_sub2_df,new_polygon_df
def run(buffey,r_slope,cwidth):
    warnings.filterwarnings('ignore')
    # 输入集水区数据，地类数据
    subcatchment_df = pd.read_excel('C:/Users/lenovo/Desktop/2025winter/newroad/5-26newsubcatchment_info.xlsx',
                                    header=0, dtype={'Outlet': str})
    subareas_df = pd.read_excel('C:/Users/lenovo/Desktop/2025winter/newroad/2.18subareas_info.xlsx', header=0)
    polygon_df = pd.read_excel('C:/Users/lenovo/Desktop/2025winter/newroad/4-13polygonpoints.xlsx', header=0)
    landuse_df = pd.read_excel(
        "C:/Users/lenovo/Desktop/2025winter/newroad/landuse_stastics-3-22.xlsx",
        header=0,
    )
    manhole_df = pd.read_excel(
        "C:/Users/lenovo/Desktop/2025winter/newroad/5-25newoutlet_merge333.xlsx",
        header=0,
    )

    polygon = {}
    for i in range(len(polygon_df)):
        if polygon_df.iloc[i, 0] not in polygon:
            polygon[polygon_df.iloc[i, 0]] = {'polygon_id': [], 'x': [], 'y': [], 'z': []}
        polygon[polygon_df.iloc[i, 0]]['polygon_id'].append(polygon_df.iloc[i, 0])
        polygon[polygon_df.iloc[i, 0]]['x'].append(polygon_df.iloc[i, 1])
        polygon[polygon_df.iloc[i, 0]]['y'].append(polygon_df.iloc[i, 2])
        polygon[polygon_df.iloc[i, 0]]['z'].append(polygon_df.iloc[i, 3])

    for key in polygon:
        if len(polygon[key]['polygon_id']) > 0:
            polygon[key]['polygon_id'].pop()
            polygon[key]['x'].pop() 
            polygon[key]['y'].pop() 
            polygon[key]['z'].pop() 
 
    polygon_out = copy.deepcopy(polygon)

    # 求每个集水区中心和等效正方形边长
    for key in polygon:
        if len(polygon[key]['polygon_id']) > 0:  
            polygon[key]['polygon_id'].pop()
            polygon[key]['x'].pop()  
            polygon[key]['y'].pop()  
            polygon[key]['z'].pop() 

    center_info = ['polygon_id', 'x', 'y', 'length']
    center_df = pd.DataFrame(columns=center_info)
    flag1 = 0
    for key, data in polygon.items():
        x = np.mean(data['x'])
        y = np.mean(data['y'])
      
        length = np.sqrt(subcatchment_df.iloc[flag1, 3] * 10000) *1
        flag1 = flag1 + 1
        row1 = {'polygon_id': key, 'x': x, 'y': y, 'length': length}
        center_df = center_df._append(row1, ignore_index=True)

   


    polygon_id = subcatchment_df.iloc[:, 0].to_frame(name=subcatchment_df.columns[0])
    polygon_id['new_column'] = polygon_id['Name'].isin(landuse_df['ID']).astype(int)


    manhole_id = subcatchment_df.iloc[:, 0].to_frame(name=subcatchment_df.columns[0])
    merge_manhole = pd.merge(manhole_id, manhole_df, left_on='Name', right_on='polygon_id', how='left')
    merge_manhole['polygon_id'] = np.where(merge_manhole['polygon_id'].isna(), 0, 1)
    manhole_df_new = pd.DataFrame(index=range(len(polygon_id)), columns=['polygon_id', 'outlet'])
    for i in range(merge_manhole.shape[0]):
        manhole_df_new.iloc[i, 0] = merge_manhole.iloc[i, 0]
        if merge_manhole.iloc[i, 1] == 0:
            manhole_df_new.iloc[i, 1] = subcatchment_df.iloc[i, 2]
        else:
            manhole_df_new.iloc[i, 1] = merge_manhole.iloc[i, 2]
    main_flag = 0

    spilt_df = polygon_spilt(landuse_df, buffey, subcatchment_df)
    column_names1 = subcatchment_df.columns

    column_names2 = subareas_df.columns
    column_polygon = ['polygon_id', 'x', 'y']
  
    output_subcatchment = pd.DataFrame(columns=column_names1)
    output_subareas = pd.DataFrame(columns=column_names2)
    output_polygon = pd.DataFrame(columns=column_polygon)
    for key, data in polygon_out.items():
        flag1 = polygon_id.iloc[main_flag, 1]
        ##分类重新划分子汇水区
        if flag1 == 1:
            spilt = spilt_df[spilt_df.iloc[:, 0] == key]
            print(spilt)
            flag2 = np.sign(spilt.iloc[0, 12] - 1)
            if flag2 < 0:
                spilt = spilt_df[spilt_df.iloc[:, 0] == key]

                if len(spilt) > 0 and all(spilt.iloc[0, 6:9] == 1):
                    sub1 = subcatchment_df.iloc[main_flag, :]
                    sub1 = sub1.to_frame().T
                    sub1.columns = subcatchment_df.columns
                    sub1.iloc[0,1]=90
                    sub2 = subareas_df.iloc[main_flag, :]
                    sub2 = sub2.to_frame().T
                    sub2.columns = subareas_df.columns
                    center = center_df.iloc[main_flag, :]
                    center = center.to_frame().T
                    center.columns = center_df.columns
                    manhole = manhole_df_new.iloc[main_flag, :]
                    manhole = manhole.to_frame().T
                    manhole.columns = manhole_df_new.columns
                    new_sub1_df, new_sub2_df, new_polygon_df = r_g_s(center, spilt, sub1, sub2, manhole, r_slope,
                                                                     column_names1, column_names2,cwidth)
                elif len(spilt) > 0 and spilt.iloc[0, 6] == 1 and spilt.iloc[0, 7] == 1 and spilt.iloc[0, 8] == 0:
                    sub1 = subcatchment_df.iloc[main_flag, :]
                    sub1 = sub1.to_frame().T
                    sub1.columns = subcatchment_df.columns
                    sub1.iloc[0, 1] = 90
                    sub2 = subareas_df.iloc[main_flag, :]
                    sub2 = sub2.to_frame().T
                    sub2.columns = subareas_df.columns
                    center = center_df.iloc[main_flag, :]
                    center = center.to_frame().T
                    center.columns = center_df.columns
                    manhole = manhole_df_new.iloc[main_flag, :]
                    manhole = manhole.to_frame().T
                    manhole.columns = manhole_df_new.columns
                    new_sub1_df, new_sub2_df, new_polygon_df = r_s(center, spilt, sub1, sub2, manhole, r_slope,
                                                                   column_names1,
                                                                   column_names2,cwidth)
                elif len(spilt) > 0 and spilt.iloc[0, 6] == 1 and spilt.iloc[0, 7] == 0 and spilt.iloc[0, 8] == 1:
                    sub1 = subcatchment_df.iloc[main_flag, :]
                    sub1 = sub1.to_frame().T
                    sub1.iloc[0, 1] = 90
                    sub1.columns = subcatchment_df.columns
                    sub2 = subareas_df.iloc[main_flag, :]
                    sub2 = sub2.to_frame().T
                    sub2.columns = subareas_df.columns
                    center = center_df.iloc[main_flag, :]
                    center = center.to_frame().T
                    center.columns = center_df.columns
                    manhole = manhole_df_new.iloc[main_flag, :]
                    manhole = manhole.to_frame().T
                    manhole.columns = manhole_df_new.columns
                    new_sub1_df, new_sub2_df, new_polygon_df = r_g(center, spilt, sub1, sub2, manhole, r_slope,
                                                                   column_names1,
                                                                   column_names2,cwidth)
                else:
                    sub1 = subcatchment_df.iloc[main_flag, :]
                    sub1 = sub1.to_frame().T
                    sub1.iloc[0, 1] = 90
                    sub1.columns = subcatchment_df.columns
                    sub2 = subareas_df.iloc[main_flag, :]
                    sub2 = sub2.to_frame().T
                    sub2.columns = subareas_df.columns
                    center = center_df.iloc[main_flag, :]
                    center = center.to_frame().T
                    center.columns = center_df.columns
                    manhole = manhole_df_new.iloc[main_flag, :]
                    manhole = manhole.to_frame().T
                    manhole.columns = manhole_df_new.columns
                    new_sub1_df, new_sub2_df, new_polygon_df = others(center, spilt, sub1, sub2, manhole,
                                                                   column_names1,
                                                                   column_names2, cwidth)
                if spilt.iloc[0, 11] == 1:

                    road_slope = 33
                    sub1 = subcatchment_df.iloc[main_flag, :]

                    sub1 = sub1.to_frame().T

                    sub1.columns = subcatchment_df.columns
                    sub1.iloc[0, 1] = 90
                    sub2 = subareas_df.iloc[main_flag, :]
                    sub2 = sub2.to_frame().T
                    sub2.columns = subareas_df.columns

                    sub2.iloc[0, 1] =0.013
                    center = center_df.iloc[main_flag, :]
                    center = center.to_frame().T
                    center.columns = center_df.columns
                    manhole = manhole_df_new.iloc[main_flag, :]
                    manhole = manhole.to_frame().T
                    manhole.columns = manhole_df_new.columns
                    extra_sub1, extra_sub2, extra_polygon = newroad(center, spilt, sub1, sub2, manhole, road_slope,
                                                                    column_names1, column_names2,cwidth)

                    new_sub1_df = pd.concat([new_sub1_df, extra_sub1], ignore_index=True)
                    new_sub2_df = pd.concat([new_sub2_df, extra_sub2], ignore_index=True)
                    new_polygon_df = pd.concat([new_polygon_df, extra_polygon], ignore_index=True)
            ## 补充道路汇水区
            elif flag2 >= 0:

                slope0 = 33
                slope1 = subcatchment_df.iloc[main_flag, 6]
                subcatchment_df.iloc[main_flag, 6] = slope0
                subcatchment_df.iloc[main_flag, 4] = 100

                manning0 = 0.013
                manning1 = subareas_df.iloc[main_flag, 2]
                subcatchment_df.iloc[main_flag, 1] = 90
                subname=f"{key}_road"
                subcatchment_df.iloc[main_flag,0]=subname
                subareas_df.iloc[main_flag, 0]=subname
                subareas_df.iloc[main_flag, 1] = manning0
                subcatchment_df.iloc[main_flag, 2] = manhole_df_new.iloc[main_flag, 1]
                new_sub1_df = subcatchment_df.iloc[main_flag, :]
                new_sub1_df = new_sub1_df.to_frame().T
                new_sub1_df.columns = subcatchment_df.columns
                new_sub2_df = subareas_df.iloc[main_flag, :]
                new_sub2_df = new_sub2_df.to_frame().T
                new_sub2_df.columns = subareas_df.columns
                new_polygon_df = pd.DataFrame(columns=['polygon_id', 'x', 'y'])
                for i in range(len(data['x'])):
                    row1 = {'polygon_id': subname, 'x': data['x'][i], 'y': data['y'][i]}
                    new_polygon_df = new_polygon_df._append(row1, ignore_index=True)

        else:

            sub1 = subcatchment_df.iloc[main_flag, :]
            sub1 = sub1.to_frame().T
            sub1.iloc[0, 1] = 90
            sub1.columns = subcatchment_df.columns
            sub2 = subareas_df.iloc[main_flag, :]
            sub2 = sub2.to_frame().T
            sub2.columns = subareas_df.columns
            center = center_df.iloc[main_flag, :]
            center = center.to_frame().T
            center.columns = center_df.columns
            manhole = manhole_df_new.iloc[main_flag, :]
            manhole = manhole.to_frame().T
            manhole.columns = manhole_df_new.columns
            new_sub1_df, new_sub2_df, new_polygon_df =others(center, spilt, sub1, sub2, manhole,
                                                           column_names1,
                                                           column_names2, cwidth)
        output_subcatchment = pd.concat([output_subcatchment, new_sub1_df], ignore_index=True)
        output_subareas = pd.concat([output_subareas, new_sub2_df], ignore_index=True)
        output_polygon = pd.concat([output_polygon, new_polygon_df], ignore_index=True)
        main_flag = main_flag + 1

    ##模型输出
    file_path1 = 'C:/Users/lenovo/Desktop/2025winter/newroad/2026507newoutput_polygon.xlsx'

    output_polygon.to_excel(file_path1, index=False, engine='openpyxl')
    file_path2 = 'C:/Users/lenovo/Desktop/2025winter/newroad/2026507newoutput_subcatchment.xlsx'
    output_subcatchment.to_excel(file_path2, index=False, engine='openpyxl')
    file_path3 = 'C:/Users/lenovo/Desktop/2025winter/newroad/2026507newoutput_subareas.xlsx'
    output_subareas.to_excel(file_path3, index=False, engine='openpyxl')
    return output_subcatchment
if __name__ == "__main__":
        ##缓冲区参数，屋顶坡度，流长参数
        run(0.2,10,0)

