SELECT
    group_id,
    flight_id,
    hotel_id,
    group_size,
    nights,
    flight_total_rub,
    hotel_total_rub,
    total_price_rub,
    budget_rub,
    baggage_included,
    stops,
    departure_time,
    arrival_time,
    arrival_day_offset,
    stars,
    breakfast_included,
    free_cancellation
FROM v_trip_options
WHERE group_id = :group_id AND total_price_rub <= budget_rub
ORDER BY total_price_rub, flight_id, hotel_id;
