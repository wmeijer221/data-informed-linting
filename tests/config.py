import dille


class TestLoadConfig:
    def test_load_config_from_str(self):
        config = dille.base.config_loading.load_config()
        print(config)
        assert True
