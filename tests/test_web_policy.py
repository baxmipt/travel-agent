import re

from travel_agent.agent.web_policy import _direct_speech, _web_overview
from travel_agent.rag.corpus import policy_chunks, policy_entries


def test_policy_overview_is_complete_and_does_not_drop_unknown_conditions():
    entries = policy_entries(policy_chunks())
    for query,count in [('Покажи условия отмены',3),('Покажи условия бронирования',4),
                        ('Какие ограничения на отмену брони?',3)]:
        answer = _web_overview(query, entries)
        assert answer and len(answer.decision_rationale.splitlines()) == count
        assert answer.rule_refs and all('[1]' in s for s in answer.decision_rationale.splitlines())
    for query in ['Какой штраф за отмену за 17 часов?', 'Покажи условия отмены без штрафа до 12 часов',
                  'Можно ли отменить билет?', 'Покажи условия отмены в кредит']:
        assert _web_overview(query, entries) is None


def test_customer_speech_preserves_numbers_negations_and_obligations():
    for entry in policy_entries(policy_chunks()):
        original = entry['text']
        customer = _direct_speech(original)
        assert re.findall(r'\d+', original) == re.findall(r'\d+', customer)
        for marker in ('не','нет','только','если','без'):
            assert len(re.findall(rf'\b{marker}\b', original, re.I)) == len(re.findall(rf'\b{marker}\b', customer, re.I))
    assert _direct_speech('Если правила отмены неизвестны, агент не должен обещать бесплатный возврат.') == 'Если правила отмены неизвестны, я не могу обещать бесплатный возврат.'
    assert 'до вашего подтверждения' in _direct_speech('Бронирование предварительное до подтверждения пользователем.')
