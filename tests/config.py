import dille


class TestLoadConfig:
    def test_load_config_from_str(self):
        config = dille.config.get_config()
        print(config)
        assert True
