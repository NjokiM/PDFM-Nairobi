//less severe violence
tab d106
tab d106, nolab

//more sever violence
tab d107
tab d107, nolab

//generate physical violence from the two variales
gen physical_violence= 0
replace physical_violence=1 if d106==1 | d107==1
replace physical_violence=. if d106==. | d107==.

tab physical_violence,m
drop if physical_violence==. 

//weighting physical_violence
//generate weighting
gen dwt= d005/1000000

tab physical_violence [iw=dwt]

//for the past 12 months
gen physical_violence12=0
replace physical_violence12=1 if inlist(d105a,1,2)|inlist(d105b,1,2)| inlist(d105c,1,2)|inlist(d105d,1,2)|inlist(d105e,1,2)|inlist(d105f,1,2)|inlist(d105j,1,2)
replace physical_violence12=. if d105a==.| d105b==.| d105c==. | d105d==.| d105e==. | d105f==. | d105j==.
tab physical_violence12

// weighting
tab physical_violence12 [iw=dwt]
tab v024    [iw=dwt]

//categorizing covariates
//age
gen age_dv=v013
replace age_dv=4 if v013==5 
replace age_dv=5 if v013==6 |v013==7
label define age_dv1 1 "15-19" 2 "20-24" 3 "25-29" 4 "30-39" 5 "40-49"
label values age_dv age_dv1
tab age_dv
tab age_dv physical_violence12
tab age_dv physical_violence12 [iw=dwt]
tab age_dv physical_violence12 [iw=dwt],row nofreq

//woman's education
gen w_education= v106
replace w_education=2 if v106==3
label define w_education1 0 "no education" 1 "primary" 2"secondary and above"
label values w_education w_education1
tab w_education
tab w_education physical_violence12 [iw=dwt]
tab w_education physical_violence12 [iw=dwt], row nofreq

//wealth
gen w_wealth=v190
label define w_wealth_f1 1 "poorest" 2 "poorer" 3 "middle" 4"richer" 5"richest"
label values w_wealth w_wealth_f1
tab w_wealth
tab w_wealth physical_violence12 [iw=dwt]
tab w_wealth physical_violence12 [iw=dwt],row nofreq
//residence
gen w_residence=v025
label define w_residence1 1 "urban" 2 "rural"
label values w_residence w_residence1
tab w_residence
tab w_residence physical_violence12 [iw=dwt]
tab w_residence physical_violence12 [iw=dwt], row nofreq

//marital status
gen w_maritalstatus=v501
replace w_maritalstatus=1 if v501==2
replace w_maritalstatus=2 if v501==3
replace w_maritalstatus=3 if v501==5 |v501==4
label define w_maritalstatus5111 0 "never married" 1 "married" 2"widow" 3"divorced/separated"
label values w_maritalstatus w_maritalstatus5111
tab w_maritalstatus,nolab
recode w_maritalstatus (0=1) (1=0)
replace w_maritalstatus=2 if w_maritalstatus==3 
tab w_maritalstatus physical_violence12 [iw=dwt]
label define w_maritalstatus7111 0 "married" 1 "never married" 2"widow/divorced/separated" 
label values w_maritalstatus w_maritalstatus7111
tab  w_maritalstatus physical_violence12 [iw=dwt]
tab w_maritalstatus physical_violence12 [iw=dwt], row nofreq 
//religion
gen w_religion=v130
replace w_religion=0 if v130==1
replace w_religion=1 if  v130==2 
replace w_religion=2 if v130==7
replace w_religion=3 if v130==3 | v130==4 | v130==5 | v130==8 | v130==9 | v130==96
replace w_religion=4 if v130==10
label define w_religion_21 0 "Catholic" 1 "Protestant" 2 "Muslim" 3"Other religions" 4 "No religion"
label values w_religion w_religion_21
tab w_religion
tab w_religion physical_violence12 [iw=dwt]
tab w_religion physical_violence12 [iw=dwt],row nofreq
//alcohol consumption
//husband's alcohol consumption
gen h_alcohol = d113
label define  h_alcohol1 0 "No" 1 "Yes"
label values  h_alcohol  h_alcohol1
tab h_alcohol
tab h_alcohol physical_violence12 [iw=dwt]
tab h_alcohol physical_violence12 [iw=dwt],row nofreq 

//employment status
gen empl_status=v717
replace empl_status=0 if v717==0
replace empl_status=1 if v717==1| v717==2 | v717==3 | v717==4| v717==5| v717==6 | v717==7 | v717==8| v717==9
replace empl_status=. if v717==98
label define empl_status_fi1 0 "no" 1 "yes" 
label values empl_status empl_status_fi1
tab empl_status
tab empl_status physical_violence12 [iw=dwt]
tab empl_status physical_violence12 [iw=dwt], row nofreq

//media exposure
gen media_exposure=0
replace media_exposure=1 if v121==1 | v169a==1 | v120==1 
replace media_exposure=. if v121==7 | v120==7 
label define media_exposure11 0 "no" 1 "yes"
label values media_exposure media_exposure11
tab media_exposure
tab media_exposure physical_violence12
tab media_exposure physical_violence12[iw=dwt]
tab media_exposure physical_violence12[iw=dwt] , row nofreq

//svyset the data
gen stratum=v023
svyset v021 [pw=dwt], strata(stratum)

//bivariate analysis
logistic physical_violence12 i.age_dv 
logistic physical_violence12 i.w_education
logistic physical_violence12 i.w_wealth
logistic physical_violence12 i.w_residence
logistic physical_violence12 i.w_maritalstatus
logistic physical_violence12 i.w_religion
logistic physical_violence12 i.h_alcohol
logistic physical_violence12 i.empl_status
logistic physical_violence12 i.media_exposure


//backward elimination
stepwise, pr(0.15): regress physical_violence12 age_dv w_education w_wealth w_residence w_maritalstatus w_religion h_alcohol empl_status media_exposure

//forward elimination
stepwise, pe(0.1): regress physical_violence12 age_dv w_education w_wealth w_residence w_maritalstatus w_religion h_alcohol empl_status media_exposure

//stepwise selection
stepwise, pe(0.1) pr(0.15): regress physical_violence12 age_dv w_education w_wealth w_residence w_maritalstatus w_religion h_alcohol empl_status media_exposure

//multivariate analysis
logistic physical_violence12 i.age_dv i.w_education i.w_wealth i.w_residence i.w_maritalstatus i.h_alcohol i.empl_status i.media_exposure
    