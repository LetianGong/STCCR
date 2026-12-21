from math import radians, cos, sin, asin, sqrt
import numpy as np
import torch


def construct_spatial_graph_according_to_Events(us, vs, venue_cnt, theta=1):
    """
    construct spatial graph according to check-in sequences
    构造位置节点矩阵，theta表示阈值，只有两个节点的连接次数超过theta时,才有边
    :param us: source nodes
    :param vs: target nodes
    :param venue_cnt: cnt of spatial nodes
    :param theta:
    :return:
    """
    import dgl
    from scipy.sparse import csr_matrix

    counts = csr_matrix((np.ones(len(us)), (us, vs)), shape=(venue_cnt, venue_cnt))
    adjacency = (counts > theta).astype(np.int64)
    return dgl.from_scipy(adjacency), adjacency.toarray()


def distance(lon1, lat1, lon2, lat2):  # 经度1，纬度1，经度2，纬度2 （十进制度数）
    """
    Calculate the great circle distance between two points
    on the earth (specified in decimal degrees)
    """
    # 将十进制度数转化为弧度
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    # haversine公式
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(min(1.0, a)))
    r = 6371  # 地球平均半径，单位为公里
    return c * r  # 单位公里


def construct_spatial_matrix_accordingDistance(distance_theta, venue_cnt, venue_lng, venue_lat):
    """
    SS_distance is a matrix records the distance (km) between two locations;
    SS_proximity is a 0-1 matrix, if the distance (km) between two locations <= distance_theta 1, else 0;
    """
    # Block rows to avoid allocating several additional venue-by-venue arrays.
    lng = np.radians(np.asarray(venue_lng, dtype=np.float64))
    lat = np.radians(np.asarray(venue_lat, dtype=np.float64))
    distances = np.empty((venue_cnt, venue_cnt))
    for start in range(0, venue_cnt, 256):
        rows = slice(start, start + 256)
        dlat = lat[rows, None] - lat
        dlng = lng[rows, None] - lng
        a = np.sin(dlat / 2) ** 2 + np.cos(lat[rows, None]) * np.cos(lat) * np.sin(dlng / 2) ** 2
        distances[rows] = 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return distances, (distances <= distance_theta).astype(np.float64)


def construct_spatial_graph_according_to_distance(distance_theta, venue_cnt, venue_lng, venue_lat):
    import dgl
    from scipy.sparse import csr_matrix

    _, adjacency = construct_spatial_matrix_accordingDistance(
        distance_theta, venue_cnt, venue_lng, venue_lat
    )
    return dgl.from_scipy(csr_matrix(adjacency)), adjacency


def construct_temporal_graph(time_interval_minutes):
    import dgl
    from scipy.sparse import csr_matrix

    if time_interval_minutes < 1 or 60 % time_interval_minutes:
        raise ValueError("The time interval must be a positive divisor of 60 minutes")
    per_hour = 60 // time_interval_minutes
    per_day = per_hour * 24
    ids = np.arange(7 * per_day)
    weekdays, times = np.divmod(ids, per_day)
    time2tid = {
        f"{week}-{time // per_hour}-{time % per_hour}": i
        for i, (week, time) in enumerate(zip(weekdays, times))
    }
    # Each node links to itself and the two adjacent slots/days, with wraparound.
    u = np.repeat(ids, 5)
    v = (u + np.tile([0, -1, 1, -per_day, per_day], len(ids))) % len(ids)
    graph = dgl.graph((u, v))
    adjacency = csr_matrix((np.ones_like(u), (u, v)), shape=(len(ids), len(ids)))
    return graph, torch.from_numpy(times), torch.from_numpy(weekdays), time2tid, adjacency.toarray()


def construct_TS_graph(
    venue_cnt,
    temporal_node_cnt,
    time2tid,
    trainX_locations,
    trainX_arrival_datetimes_weekday,
    trainX_arrival_datetimes_hour,
    trainX_arrival_datetimes_minute,
    theta=1,
):
    """Threshold counts of time-location pairs in the training split only."""
    from scipy.sparse import csr_matrix

    rows, columns = [], []
    for locations, weekdays, hours, minutes in zip(
        trainX_locations,
        trainX_arrival_datetimes_weekday,
        trainX_arrival_datetimes_hour,
        trainX_arrival_datetimes_minute,
    ):
        for loc, day, hour, minute in zip(locations, weekdays, hours, minutes):
            rows.append(time2tid[f"{day}-{hour}-{minute}"])
            columns.append(loc)
    counts = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(temporal_node_cnt, venue_cnt))
    return (counts > theta).astype(np.int64).toarray()
