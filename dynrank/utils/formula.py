from dynrank.utils.score import Score

class Formula:

    def calculate_tec_risk_score(risk):
        pr = Score.get_pr_score(risk.pr)
        ui = Score.get_ui_score(risk.ui)
        c = Score.get_impact_score(risk.confidentiality)
        i = Score.get_impact_score(risk.integrity)
        a = Score.get_impact_score(risk.availability)

        the = 1 - (1 - c) * (1 - i) * (1 - a)
        return 0.4 * risk.pte + 0.2 * pr + 0.2 * ui + 0.2 * the
