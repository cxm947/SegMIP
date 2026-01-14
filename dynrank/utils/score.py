class Score:
    score_mapping = {
        "High": 0.56,
        "Medium": 0.22,
        "Low": 0.1
    }
    @staticmethod
    def get_pr_score(pr):
        if(pr == "None"):
            return 0.85
        elif(pr == "Low"):
            return 0.62
        elif(pr == "High"):
            return 0.27
        else:
            return 0.01

    @staticmethod
    def get_ui_score(ui):
        if(ui == "None"):
            return 0.85
        elif(ui == "Required"):
            return 0.62
        else:
            return 0.01
    @staticmethod
    def get_impact_score(impact):
        if(impact == "high"):
            return 0.56
        elif(impact == "medium"):
            return 0.22
        elif(impact == "low"):
            return 0.1
        else:
            return 0.01
