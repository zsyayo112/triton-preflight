from common import extend


def test_glm_4_7_flash(): extend(576, 512, heads=(20, 1))  # GLM-4.7-Flash，单卡 20 个头，MLA
