from ehai.aqi import categorize_us_aqi


def test_us_aqi_categories() -> None:
    assert categorize_us_aqi(40)["category"] == "good"
    assert categorize_us_aqi(80)["category"] == "moderate"
    assert categorize_us_aqi(120)["category"] == "unhealthy_for_sensitive_groups"
    assert categorize_us_aqi(180)["category"] == "unhealthy"
    assert categorize_us_aqi(250)["category"] == "very_unhealthy"
    assert categorize_us_aqi(350)["category"] == "hazardous"
