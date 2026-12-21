import pytest

from app.init_db import DEMO_COMPARISON
from app.integrations.maps import DEMO_LANDMARKS
from app.rental.commute import Coordinates
from app.rental.districts import (
    DISTRICT_CENTERS,
    LANDMARK_DISTRICTS,
    extract_district_from_text,
    list_city_districts,
    match_landmark_district,
    normalize_district,
    ordered_adjacent_districts,
    resolve_keyword_district,
)
from evals.dialogue_fixtures import COMMUTE_SECONDS


@pytest.mark.parametrize(
    ("city", "short", "district"),
    [
        ("上海", "普陀", "普陀区"),
        ("上海市", "浦东", "浦东新区"),
        ("杭州", "滨江", "滨江区"),
        ("南京", "鼓楼", "鼓楼区"),
        ("成都", "双流", "双流区"),
        ("重庆", "两江", "两江新区"),
        ("苏州", "昆山", "昆山市"),
    ],
)
def test_standard_and_short_district_names(city, short, district):
    assert normalize_district(city, f" {short} ") == district
    assert normalize_district(city, district) == district
    assert normalize_district(city, f"{short}未知公司") is None


def test_district_extraction_uses_explicit_names_and_city_context():
    assert extract_district_from_text("上海", "上海市普陀区新国脉大厦") == "普陀区"
    assert extract_district_from_text("上海", "上海普陀") == "普陀区"
    assert extract_district_from_text("上海", "普陀区市民活动中心") == "普陀区"
    assert extract_district_from_text("杭州", "浙江省杭州市滨江区西兴街道") == "滨江区"
    assert extract_district_from_text("北京", "上海市普陀区新国脉大厦") is None
    assert extract_district_from_text("北京", "长春市朝阳区某大厦") is None
    assert extract_district_from_text("上海", "普陀区或长宁区") is None
    assert extract_district_from_text("杭州", "滨江大道某公司") is None
    assert extract_district_from_text("苏州", "苏州昆山市花桥镇") == "昆山市"
    assert normalize_district("重庆", "江北区") == "两江新区"
    assert resolve_keyword_district("重庆", "渝北区某处") is None
    assert resolve_keyword_district("上海", "浦东附近") == "浦东新区"
    assert resolve_keyword_district("上海", "普陀区或黄浦区") is None
    assert resolve_keyword_district("杭州", "滨江大道某公司") is None
    assert resolve_keyword_district("上海", "两室一厅") is None


def test_twelve_city_district_graph_is_complete_and_symmetric():
    expected_counts = {
        "北京": 16,
        "上海": 16,
        "杭州": 13,
        "深圳": 9,
        "广州": 11,
        "成都": 20,
        "武汉": 13,
        "南京": 11,
        "苏州": 9,
        "天津": 16,
        "重庆": 37,
        "西安": 13,
    }
    assert set(DISTRICT_CENTERS) == set(expected_counts)
    for city, count in expected_counts.items():
        districts = list_city_districts(city)
        assert len(districts) == count
        assert set(districts) == set(DISTRICT_CENTERS[city])
        for district in districts:
            center = DISTRICT_CENTERS[city][district]
            assert 100 < center.lng < 125 and 20 < center.lat < 45
            adjacent = ordered_adjacent_districts(city, district)
            assert adjacent and district not in adjacent
            assert len(adjacent) == len(set(adjacent))
            for neighbor in adjacent:
                assert neighbor in districts
                assert district in ordered_adjacent_districts(city, neighbor)
    assert ordered_adjacent_districts("上海", "不存在区") == []
    assert list_city_districts("不存在市") == ()


def test_neighbors_are_ranked_by_district_center_or_supplied_origin():
    assert ordered_adjacent_districts("上海", "普陀") == [
        "长宁区",
        "静安区",
        "宝山区",
        "嘉定区",
    ]
    near_baoshan = Coordinates(lng=121.46, lat=31.34)
    assert ordered_adjacent_districts("上海", "普陀", origin_coords=near_baoshan) == [
        "宝山区",
        "静安区",
        "长宁区",
        "嘉定区",
    ]


def test_offline_dictionary_covers_existing_demo_and_eval_addresses():
    assert set(LANDMARK_DISTRICTS) == set(DEMO_LANDMARKS)
    for city, landmarks in DEMO_LANDMARKS.items():
        assert set(landmarks) <= set(LANDMARK_DISTRICTS[city])
        for landmark, district in LANDMARK_DISTRICTS[city].items():
            assert district in list_city_districts(city)
            assert match_landmark_district(city, landmark) == district
    for origin_city, origin, dest_city, dest in COMMUTE_SECONDS:
        assert match_landmark_district(origin_city, origin)
        assert match_landmark_district(dest_city, dest)
    for address, *_ in DEMO_COMPARISON.values():
        assert match_landmark_district("杭州", address)


@pytest.mark.parametrize(
    ("city", "landmark", "district"),
    [
        ("上海", "新国脉大厦", "普陀区"),
        ("上海", "张江高科地铁站", "浦东新区"),
        ("杭州", "杭州东站", "上城区"),
        ("杭州", "西兴地铁站", "滨江区"),
        ("杭州", "阿里巴巴西溪园区", "余杭区"),
        ("北京", "北京南站", "丰台区"),
        ("深圳", "深圳北站", "龙华区"),
        ("广州", "琶洲会展中心", "海珠区"),
        ("成都", "天府软件园", "武侯区"),
        ("武汉", "武汉站", "洪山区"),
        ("南京", "南京南站", "雨花台区"),
        ("苏州", "金鸡湖", "吴中区"),
        ("天津", "天津站", "河北区"),
        ("重庆", "重庆江北国际机场", "两江新区"),
        ("西安", "西安北站", "未央区"),
    ],
)
def test_keyword_targets_the_district_for_a_known_landmark(city, landmark, district):
    assert resolve_keyword_district(city, landmark) == district
