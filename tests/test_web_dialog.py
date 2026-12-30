from travel_agent.agent.web_dialog import budget_reply, buttons, english_overview, english_summary, navigation, policy_offer
from travel_agent.agent.web_policy import source_section
from travel_agent.agent.schemas import AgentAnswer, RuleRef
from travel_agent.agent.trip_request import TripRequestDelta, apply_delta


def test_confirmation_and_navigation_preserve_the_intended_action():
    from travel_agent.agent.web_locale import reply_language
    assert reply_language('/help',None)=='ru'
    assert reply_language('/options 1','en')=='en'
    assert reply_language('/rules What are the cancellation rules?',None)=='en'
    for text in ['Да','Да, поднять','Подними бюджет','Установить','Yes']:
        assert budget_reply(text) == (True,'')
    assert budget_reply('Да, а тур что предлагает?') == (True,'а тур что предлагает?')
    for text in ['Нет','Нет смысла','Не установить','Да, но не повышай бюджет']:
        assert budget_reply(text) == (False,'')
    assert budget_reply('Да, если в пределах бюджета') == (None,'')
    for text in ['Ладно что там в итоге?','Вернись к подбору','Покажи варианты','Продолжим']:
        assert navigation(text) == '/continue'
    assert navigation('Покажи мою заявку') == '/status'
    assert navigation('Отмени последнюю правку') == '/undo'
    assert navigation('Покажи условия отмены') is None
    assert english_overview('What are the cancellation restrictions?') == 'Покажи условия отмены'
    assert english_overview('What are the cancellation rules after 17 hours?') is None
    assert '120000' in english_summary({'destination':'AER','budget_rub':120000})
    actions = dict(buttons({},[],('raise',216000),('confirm',),None))
    assert actions['Установить 216000 ₽']=='/budget yes' and actions['Оставить бюджет']=='/budget no'
    assert 'Ручная кладь' in dict(buttons({},[],None,('baggage_required',),None))
    req = {'destination':'KZN','budget_rub':160000}
    apply_delta(req,TripRequestDelta(),text='Оставь те же даты и направление, но бюджет сократился на 20 000 рублей')
    assert req == {'destination':'KZN','budget_rub':140000}


def test_policy_actions_require_supported_evidence_and_open_only_the_cited_section():
    answer=AgentAnswer('info',decision_rationale='Бесплатная отмена допускается только для вариантов, у которых это явно указано в данных. [1]',
                       rule_refs=[RuleRef('data/documents/01_booking_rules.md','Возвраты и отмены','booking_rules')])
    offer=policy_offer('Какие условия отмены?',answer,{})
    assert offer['delta']=={'free_cancellation':True}
    assert policy_offer('Какие условия отмены билета?',answer,{}) is None
    assert policy_offer('Какой штраф за 17 часов?',AgentAnswer('info'),{}) is None
    assert policy_offer('Какие условия отмены?',answer,{'amenities':{'free_cancellation_required':True}}) is None
    hand = AgentAnswer('info',decision_rationale='Если пользователь явно просит ручную кладь без багажа ради экономии, агент может рекомендовать такие тарифы. [1]',rule_refs=answer.rule_refs)
    assert policy_offer('Когда можно лететь с ручной кладью?',hand,{}) is None
    actions=dict(buttons({},[],('raise',216000),None,offer))
    assert actions[offer['label']]=='/apply' and '/budget yes' in actions.values()
    body=source_section('# Документ\n\n## Общие\nЛишнее\n\n## Возвраты и отмены\n1. Условие\n\n## Другое\nЛишнее','Возвраты и отмены')
    assert '1. Условие' in body and 'Лишнее' not in body and '# Документ' in body
