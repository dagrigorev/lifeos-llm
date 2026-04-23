$body = @{
    model = "lifeos-telemetry-v1"
    stream = $false
    format = @{
        type = "object"
        properties = @{
            event = @{
                type = "object"
                properties = @{
                    eventId = @{ type = "string" }
                    userId = @{ type = "string" }
                    deviceId = @{ type = "string" }
                    source = @{ type = "string" }
                    eventType = @{ type = "string" }
                    occurredAtLocal = @{ type = "string" }
                    timezone = @{ type = "string" }
                    location = @{
                        type = "object"
                        properties = @{
                            placeLabel = @{ type = "string" }
                        }
                        required = @("placeLabel")
                    }
                    payload = @{ type = "object" }
                }
                required = @(
                    "eventId",
                    "userId",
                    "deviceId",
                    "source",
                    "eventType",
                    "occurredAtLocal",
                    "timezone",
                    "location",
                    "payload"
                )
            }
        }
        required = @("event")
    }
    messages = @(
        @{
            role = "system"
            content = "You are the telemetry synthesis model for the LifeOS simulator. Read the input contract and return only valid JSON matching the required schema. Generate exactly one realistic next device event. Respect observable sources, device capabilities, and time context. Do not invent hidden facts."
        },
        @{
            role = "user"
            content = @'
{"requestId":"telemetry_req_persona_000614_030","mode":"GenerateNextDeviceEvent","context":{"user":{"userId":"persona_000614","personaId":"persona_000614","fullName":"Михаил Смирнов","firstName":"Михаил","lastName":"Смирнов","archetype":"OverloadedMidLevelManager","gender":"Male","birthDate":"1974-03-14","age":50,"occupation":"Operations Manager","industry":"Logistics","employer":"ГК «Лайм»","city":"Новосибирск","timezone":"Asia/Novosibirsk"},"timeContext":{"localDate":"2024-10-21","localDateTime":"2024-10-21T15:34:00","dayOfWeek":"Monday","partOfDay":"Afternoon","isWeekend":false},"observableSources":["phone.screen","phone.notes","phone.calls","phone.calls_summary","phone.wallet","phone.calendar","desktop.activity","desktop.files","taxi.app","bank.push"],"availableDevices":["phone.main","phone.pens","laptop.work","desktop.companymonitor","watch.wayos"],"recentEvents":[{"eventId":"evt_id_000025","source":"phone.screen","eventType":"screen_lock","occurredAt":"2024-10-21T13:39:00"},{"eventId":"evt_id_000026","source":"phone.notes","eventType":"note_opened","occurredAt":"2024-10-21T13:57:00"},{"eventId":"evt_id_000027","source":"phone.notes","eventType":"note_edited","occurredAt":"2024-10-21T13:59:00","payload":{"noticeCategory":"PersonalPlanning","notesSummary":"Не забудь про магазин в пятницу"}},{"eventId":"evt_id_000028","source":"phone.calendar","eventType":"calendar_event_updated","occurredAt":"2024-10-21T14:00:00","payload":{"eventCategory":"Gym","scheduledAction":"go_to_gym"}},{"eventId":"evt_id_000029","source":"phone.screen","eventType":"screen_unlock","occurredAt":"2024-10-21T15:32:00"},{"eventId":"evt_id_000030","source":"phone.wallet","eventType":"merchant_payment","occurredAt":"2024-10-21T15:33:00","payload":{"merchant":"Surf Coffee","amount":795,"currency":"RUB","category":"food_and_drink","paymentMethod":"Card"}},{"eventId":"evt_id_000031","source":"bank.push","eventType":"merchant_payment_confirmation","occurredAt":"2024-10-21T15:34:00","payload":{"merchant":"Surf Coffee","amount":795,"currency":"RUB","category":"food_and_drink","paymentMethod":"Card"}}],"generationRules":{"returnJsonOnly":true,"generateExactlyOneEvent":true,"mustRespectObservableSources":true,"mustRespectDeviceCapabilities":true,"mustNotInventHiddenFacts":true}}}
'@
        }
    )
} | ConvertTo-Json -Depth 20

Invoke-RestMethod -Uri "http://localhost:11434/api/chat" -Method Post -ContentType "application/json" -Body $body