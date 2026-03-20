Problem Statement :
This AI model is designed to support hospitals and doctors in identifying heart disease in patients through an automated
system. It analyzes different medical factors and predicts the likelihood that a person has heart disease. The model
provides a probability score, showing the percentage chance that a patient is affected or not.

A threshold of 0.3 is used because, in medical diagnosis, it is safer to mistakenly label a healthy person as sick than
to miss a patient who actually has heart disease. Misdiagnosing a sick patient as healthy can lead to serious and
potentially life-threatening consequences.

The model is trained on the Heart Disease Cleveland dataset. For example, if out of 100 patients only 10 are truly sick
and the model predicts all of them as healthy, it would still show 90% accuracy. However, this would clearly be a poor
and unreliable model because it completely fails to identify the patients who need medical attention.The primary metric
for this model is Recall. In healthcare, such failure could put human lives at serious risk.
