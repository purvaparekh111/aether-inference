from regression_stats import paired_review

def test_exact_paired():
    identity={str(i):{"question":str(i)} for i in range(6)}
    a={"case_identity":identity,"cases":[{"id":i,"answer_review":False} for i in identity]}
    b={"case_identity":identity,"cases":[{"id":i,"answer_review":True} for i in identity]}
    assert paired_review(a,b)["p_value"]==0.03125
    assert paired_review(a,a)["p_value"]==1
