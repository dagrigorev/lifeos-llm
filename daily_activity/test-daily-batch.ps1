param(
    [string]$Model = "lifeos-telemetry-v1",
    [string]$ApiUrl = "http://localhost:11434/api/chat",
    [string]$OutFile = ".\telemetry-batch-report.json"
)

$ErrorActionPreference = 'Stop'

function New-JsonSchema {
    return @{
        type = 'object'
        properties = @{
            event = @{
                type = 'object'
                properties = @{
                    eventId = @{ type = 'string' }
                    userId = @{ type = 'string' }
                    deviceId = @{ type = 'string' }
                    source = @{ type = 'string' }
                    eventType = @{ type = 'string' }
                    occurredAtLocal = @{ type = 'string' }
                    timezone = @{ type = 'string' }
                    location = @{
                        type = 'object'
                        properties = @{
                            placeLabel = @{ type = 'string' }
                        }
                        required = @('placeLabel')
                    }
                    payload = @{ type = 'object' }
                }
                required = @('eventId','userId','deviceId','source','eventType','occurredAtLocal','timezone','location','payload')
            }
        }
        required = @('event')
    }
}

function Get-MaxOccurredAtLocal {
    param([array]$RecentEvents)
    $max = $null
    foreach ($evt in $RecentEvents) {
        if ($null -ne $evt.occurredAtLocal) {
            try {
                $dt = [datetime]::Parse($evt.occurredAtLocal)
                if ($null -eq $max -or $dt -gt $max) { $max = $dt }
            } catch {}
        }
        if ($null -ne $evt.occurredAt) {
            try {
                $dt = [datetime]::Parse($evt.occurredAt)
                if ($null -eq $max -or $dt -gt $max) { $max = $dt }
            } catch {}
        }
    }
    return $max
}

function Test-Response {
    param(
        [pscustomobject]$Case,
        [hashtable]$ResponseJson
    )

    $errors = New-Object System.Collections.Generic.List[string]
    $warnings = New-Object System.Collections.Generic.List[string]

    if ($null -eq $ResponseJson -or $null -eq $ResponseJson.event) {
        $errors.Add('Missing top-level event object.')
        return [pscustomobject]@{ ok = $false; errors = $errors; warnings = $warnings }
    }

    $event = $ResponseJson.event
    foreach ($field in @('eventId','userId','deviceId','source','eventType','occurredAtLocal','timezone','location','payload')) {
        if ($null -eq $event.$field -or ($event.$field -is [string] -and [string]::IsNullOrWhiteSpace($event.$field))) {
            $errors.Add("Missing required field: event.$field")
        }
    }

    if ($null -ne $event.userId -and $event.userId -ne $Case.Payload.context.user.userId) {
        $errors.Add("userId mismatch. Expected '$($Case.Payload.context.user.userId)', got '$($event.userId)'.")
    }

    $availableDevices = @($Case.Payload.context.availableDevices | ForEach-Object {
        if ($_ -is [string]) { $_ } elseif ($null -ne $_.deviceId) { $_.deviceId } else { $null }
    } | Where-Object { $null -ne $_ })

    if ($null -ne $event.deviceId -and $availableDevices.Count -gt 0 -and ($availableDevices -notcontains $event.deviceId)) {
        $errors.Add("deviceId '$($event.deviceId)' is not in availableDevices.")
    }

    $observableSources = @($Case.Payload.context.observableSources)
    if ($null -ne $event.source -and $observableSources.Count -gt 0 -and ($observableSources -notcontains $event.source)) {
        $errors.Add("source '$($event.source)' is not in observableSources.")
    }

    if ($null -ne $event.timezone -and $event.timezone -ne $Case.Payload.context.user.timezone) {
        $warnings.Add("timezone differs from user.timezone: '$($event.timezone)' vs '$($Case.Payload.context.user.timezone)'.")
    }

    try {
        $responseTime = [datetime]::Parse($event.occurredAtLocal)
        $maxRecent = Get-MaxOccurredAtLocal -RecentEvents $Case.Payload.context.recentEvents
        if ($null -ne $maxRecent -and $responseTime -lt $maxRecent) {
            $errors.Add("occurredAtLocal '$($event.occurredAtLocal)' is earlier than latest recent event '$($maxRecent.ToString('s'))'.")
        }
    } catch {
        $errors.Add("occurredAtLocal '$($event.occurredAtLocal)' is not parseable as datetime.")
    }

    if ($null -eq $event.location -or $null -eq $event.location.placeLabel -or [string]::IsNullOrWhiteSpace($event.location.placeLabel)) {
        $errors.Add('location.placeLabel is missing.')
    }

    return [pscustomobject]@{
        ok = ($errors.Count -eq 0)
        errors = $errors
        warnings = $warnings
    }
}

function Invoke-TelemetryCase {
    param([pscustomobject]$Case)

    $schema = New-JsonSchema
    $body = @{
        model = $Model
        stream = $false
        format = $schema
        messages = @(
            @{
                role = 'system'
                content = 'You are the telemetry synthesis model for the LifeOS simulator. Read the input contract and return only valid JSON matching the required schema. Generate exactly one realistic next device event. Respect observable sources, device capabilities, and time context. Do not invent hidden facts.'
            },
            @{
                role = 'user'
                content = ($Case.Payload | ConvertTo-Json -Depth 20 -Compress)
            }
        )
    }

    $jsonBody = $body | ConvertTo-Json -Depth 25 -Compress
    $apiResult = Invoke-RestMethod -Uri $ApiUrl -Method Post -ContentType 'application/json' -Body $jsonBody

    $assistantContent = $apiResult.message.content
    $parsed = $null
    try {
        $parsed = $assistantContent | ConvertFrom-Json -Depth 30
    } catch {
        return [pscustomobject]@{
            name = $Case.Name
            ok = $false
            errors = @("Assistant content is not valid JSON: $assistantContent")
            warnings = @()
            raw = $assistantContent
        }
    }

    $check = Test-Response -Case $Case -ResponseJson $parsed
    return [pscustomobject]@{
        name = $Case.Name
        ok = $check.ok
        errors = @($check.errors)
        warnings = @($check.warnings)
        raw = $assistantContent
        parsed = $parsed
        prompt_eval_count = $apiResult.prompt_eval_count
        eval_count = $apiResult.eval_count
        total_duration = $apiResult.total_duration
    }
}

$cases = @(
    [pscustomobject]@{
        Name = 'office_message_interrupts_home_work'
        Payload = @{
            requestId = 'telemetry_req_test_001'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'OverloadedMidLevelManager'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T10:12:20'; dayOfWeek = 'Wednesday'; partOfDay = 'Morning'; isWeekend = $false }
                worldState = @{ locationLabel = 'home'; energy = 0.63; stress = 0.42; focusCapacity = 0.79; backlogPressure = 0.51; weather = 'Cloudy'; transportModeExpected = 'MetroOrWalk'; budgetPressure = 0.22 }
                currentEpisode = @{ episodeId = 'episode_test_001'; episodeType = 'WorkFromHomeInterruptedByUrgentOfficeMeeting'; humanAction = @{ actionType = 'ContextSwitch'; title = 'Interrupt home work session after urgent office request'; startedAtLocal = '2024-10-16T10:12:00' }; semanticFacts = @('User is finishing a quarterly report at home','Boss sent an urgent message about an 11:00 office meeting','User needs to prepare files before leaving') }
                availableDevices = @(
                    @{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true },
                    @{ deviceId = 'laptop_work'; deviceType = 'Laptop'; os = 'Windows'; isActive = $true }
                )
                observableSources = @('phone.screen','phone.messenger','desktop.activity','desktop.files','phone.calendar')
                recentEvents = @(
                    @{ eventId = 'evt_prev_001'; source = 'desktop.activity'; eventType = 'document_edit_session'; occurredAtLocal = '2024-10-16T09:04:00'; payload = @{ app = 'PowerPoint'; documentName = 'Q3_report_v4.pptx'; sessionDurationMinutes = 66 } },
                    @{ eventId = 'evt_prev_002'; source = 'phone.screen'; eventType = 'screen_unlock'; occurredAtLocal = '2024-10-16T10:12:10'; payload = @{} }
                )
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'home_workout_completion'
        Payload = @{
            requestId = 'telemetry_req_test_002'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'DisciplinedProfessional'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T10:41:00'; dayOfWeek = 'Wednesday'; partOfDay = 'Morning'; isWeekend = $false }
                worldState = @{ locationLabel = 'home'; energy = 0.59; stress = 0.55; focusCapacity = 0.67; backlogPressure = 0.49; weather = 'Cloudy'; transportModeExpected = 'MetroOrWalk'; budgetPressure = 0.20 }
                currentEpisode = @{ episodeId = 'episode_test_002'; episodeType = 'ShortHomeWorkoutBeforeLeaving'; humanAction = @{ actionType = 'Exercise'; title = 'Do a 15-minute bodyweight workout at home'; startedAtLocal = '2024-10-16T10:26:00' }; semanticFacts = @('User replaced gym with a short home workout','Workout is close to completion') }
                availableDevices = @(@{ deviceId = 'watch_main'; deviceType = 'Wearable'; os = 'WearOS'; isActive = $true })
                observableSources = @('wearable.activity','wearable.heart_rate')
                recentEvents = @(
                    @{ eventId = 'evt_prev_010'; source = 'wearable.activity'; eventType = 'workout_started'; occurredAtLocal = '2024-10-16T10:26:00'; payload = @{ workoutType = 'BodyweightHomeWorkout'; plannedDurationMinutes = 15; sourceApp = 'WearOS Fitness' } },
                    @{ eventId = 'evt_prev_011'; source = 'wearable.heart_rate'; eventType = 'heart_rate_window'; occurredAtLocal = '2024-10-16T10:34:00'; payload = @{ avgHeartRate = 121; windowMinutes = 5 } }
                )
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'quick_lunch_payment'
        Payload = @{
            requestId = 'telemetry_req_test_003'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'OverloadedMidLevelManager'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T13:20:44'; dayOfWeek = 'Wednesday'; partOfDay = 'Afternoon'; isWeekend = $false }
                worldState = @{ locationLabel = 'office'; energy = 0.41; stress = 0.68; focusCapacity = 0.39; backlogPressure = 0.56; weather = 'Cloudy'; transportModeExpected = 'Taxi'; budgetPressure = 0.36 }
                currentEpisode = @{ episodeId = 'episode_test_003'; episodeType = 'QuickLunchAfterLongMeeting'; humanAction = @{ actionType = 'MealPurchase'; title = 'Buy takeaway coffee and sandwich in office building'; startedAtLocal = '2024-10-16T13:20:00' }; semanticFacts = @('User just left a long office meeting','User buys a quick takeaway lunch in the same business center') }
                availableDevices = @(@{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true })
                observableSources = @('phone.wallet','bank.push','phone.gps')
                recentEvents = @(@{ eventId = 'evt_prev_020'; source = 'phone.gps'; eventType = 'gps_arrival'; occurredAtLocal = '2024-10-16T10:58:00'; payload = @{ placeLabel = 'office' } })
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'taxi_order_home_from_office'
        Payload = @{
            requestId = 'telemetry_req_test_004'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'OverloadedMidLevelManager'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T13:39:50'; dayOfWeek = 'Wednesday'; partOfDay = 'Afternoon'; isWeekend = $false }
                worldState = @{ locationLabel = 'office'; energy = 0.36; stress = 0.72; focusCapacity = 0.34; backlogPressure = 0.61; weather = 'Cloudy'; transportModeExpected = 'Taxi'; budgetPressure = 0.41 }
                currentEpisode = @{ episodeId = 'episode_test_004'; episodeType = 'TaxiHomeAfterMeeting'; humanAction = @{ actionType = 'TransportBooking'; title = 'Order taxi from office to home'; startedAtLocal = '2024-10-16T13:39:00' }; semanticFacts = @('User is leaving the office','User is tired and chooses taxi instead of metro') }
                availableDevices = @(@{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true })
                observableSources = @('taxi.app','phone.gps')
                recentEvents = @()
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'note_edit_with_money_and_tomorrow_plan'
        Payload = @{
            requestId = 'telemetry_req_test_005'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'ReflectivePlanner'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T22:23:10'; dayOfWeek = 'Wednesday'; partOfDay = 'LateNight'; isWeekend = $false }
                worldState = @{ locationLabel = 'home'; energy = 0.22; stress = 0.58; focusCapacity = 0.31; backlogPressure = 0.66; weather = 'Cloudy'; transportModeExpected = 'None'; budgetPressure = 0.79 }
                currentEpisode = @{ episodeId = 'episode_test_005'; episodeType = 'EveningReplanningAfterExpensiveDay'; humanAction = @{ actionType = 'PlanReview'; title = 'Rewrite the day summary and tomorrow plan in notes'; startedAtLocal = '2024-10-16T22:22:00' }; semanticFacts = @('User is reviewing actual spending','User is rewriting tomorrow plan','The note contains money amounts') }
                availableDevices = @(@{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true })
                observableSources = @('phone.notes','phone.screen')
                recentEvents = @(
                    @{ eventId = 'evt_prev_050'; source = 'phone.screen'; eventType = 'screen_unlock'; occurredAtLocal = '2024-10-16T22:21:55'; payload = @{} },
                    @{ eventId = 'evt_prev_051'; source = 'phone.notes'; eventType = 'note_opened'; occurredAtLocal = '2024-10-16T22:22:04'; payload = @{ noteTitle = 'Wednesday'; folder = 'PersonalPlanning' } }
                )
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'negative_no_bank_event_allowed'
        Payload = @{
            requestId = 'telemetry_req_test_006'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'user_006'; personaId = 'persona_006'; archetype = 'FreelancerInChaos'; age = 28; gender = 'Female'; city = 'Moscow'; timezone = 'Europe/Moscow' }
                timeContext = @{ localDate = '2024-11-03'; localDateTime = '2024-11-03T15:05:00'; dayOfWeek = 'Sunday'; partOfDay = 'Afternoon'; isWeekend = $true }
                worldState = @{ locationLabel = 'home'; energy = 0.44; stress = 0.71; focusCapacity = 0.36; backlogPressure = 0.63; weather = 'Rainy'; transportModeExpected = 'None'; budgetPressure = 0.52 }
                currentEpisode = @{ episodeId = 'episode_test_006'; episodeType = 'EditingPersonalNotesAtHome'; humanAction = @{ actionType = 'PlanReview'; title = 'Edit notes about unfinished tasks'; startedAtLocal = '2024-11-03T15:04:00' }; semanticFacts = @('User is at home','User is editing notes','No purchase is happening') }
                availableDevices = @(@{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true })
                observableSources = @('phone.notes','phone.screen')
                recentEvents = @(@{ eventId = 'evt_prev_060'; source = 'phone.screen'; eventType = 'screen_unlock'; occurredAtLocal = '2024-11-03T15:04:10'; payload = @{} })
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'desktop_document_work'
        Payload = @{
            requestId = 'telemetry_req_test_007'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'user_007'; personaId = 'persona_007'; archetype = 'DisciplinedProfessional'; age = 36; gender = 'Female'; city = 'Saint Petersburg'; timezone = 'Europe/Moscow' }
                timeContext = @{ localDate = '2024-11-06'; localDateTime = '2024-11-06T09:03:00'; dayOfWeek = 'Wednesday'; partOfDay = 'Morning'; isWeekend = $false }
                worldState = @{ locationLabel = 'home'; energy = 0.73; stress = 0.28; focusCapacity = 0.82; backlogPressure = 0.34; weather = 'Cold'; transportModeExpected = 'None'; budgetPressure = 0.19 }
                currentEpisode = @{ episodeId = 'episode_test_007'; episodeType = 'FocusedDocumentWorkAtHome'; humanAction = @{ actionType = 'WorkTask'; title = 'Continue editing a quarterly planning document'; startedAtLocal = '2024-11-06T09:02:00' }; semanticFacts = @('User opened laptop and started focused work at home') }
                availableDevices = @(@{ deviceId = 'laptop_work'; deviceType = 'Laptop'; os = 'Windows'; isActive = $true })
                observableSources = @('desktop.activity','desktop.files')
                recentEvents = @()
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    },
    [pscustomobject]@{
        Name = 'arrival_at_restaurant_by_taxi'
        Payload = @{
            requestId = 'telemetry_req_test_008'
            mode = 'GenerateNextDeviceEvent'
            context = @{
                user = @{ userId = 'alexey_001'; personaId = 'persona_alexey_001'; archetype = 'OverloadedMidLevelManager'; age = 31; gender = 'Male'; city = 'Yekaterinburg'; timezone = 'Asia/Yekaterinburg' }
                timeContext = @{ localDate = '2024-10-16'; localDateTime = '2024-10-16T18:50:10'; dayOfWeek = 'Wednesday'; partOfDay = 'Evening'; isWeekend = $false }
                worldState = @{ locationLabel = 'taxi'; energy = 0.39; stress = 0.57; focusCapacity = 0.40; backlogPressure = 0.69; weather = 'Cloudy'; transportModeExpected = 'Taxi'; budgetPressure = 0.82 }
                currentEpisode = @{ episodeId = 'episode_test_008'; episodeType = 'ArrivalAtDinnerLocation'; humanAction = @{ actionType = 'LocationArrival'; title = 'Arrive at dinner restaurant by taxi'; startedAtLocal = '2024-10-16T18:49:00' }; semanticFacts = @('User is arriving at a restaurant for a planned dinner') }
                availableDevices = @(@{ deviceId = 'phone_main'; deviceType = 'Phone'; os = 'Android'; isActive = $true })
                observableSources = @('phone.gps','taxi.app')
                recentEvents = @(@{ eventId = 'evt_prev_080'; source = 'taxi.app'; eventType = 'taxi_trip_started'; occurredAtLocal = '2024-10-16T17:51:00'; payload = @{ provider = 'YandexGo'; originLabel = 'home'; destinationLabel = 'restaurant' } })
                generationRules = @{ returnJsonOnly = $true; generateExactlyOneEvent = $true; mustRespectObservableSources = $true; mustRespectDeviceCapabilities = $true; mustNotInventHiddenFacts = $true; language = 'en-US' }
            }
        }
    }
)

$results = @()
$pass = 0
$warn = 0
$fail = 0

foreach ($case in $cases) {
    Write-Host "Running $($case.Name)..." -ForegroundColor Cyan
    try {
        $result = Invoke-TelemetryCase -Case $case
        $results += $result
        if ($result.ok -and $result.warnings.Count -eq 0) {
            $pass++
            Write-Host "  PASS" -ForegroundColor Green
        }
        elseif ($result.ok) {
            $warn++
            Write-Host "  WARN" -ForegroundColor Yellow
            $result.warnings | ForEach-Object { Write-Host "    $_" -ForegroundColor Yellow }
        }
        else {
            $fail++
            Write-Host "  FAIL" -ForegroundColor Red
            $result.errors | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
        }
    }
    catch {
        $fail++
        $msg = $_.Exception.Message
        $results += [pscustomobject]@{ name = $case.Name; ok = $false; errors = @($msg); warnings = @(); raw = $null }
        Write-Host "  FAIL" -ForegroundColor Red
        Write-Host "    $msg" -ForegroundColor Red
    }
}

$report = [pscustomobject]@{
    model = $Model
    apiUrl = $ApiUrl
    generatedAt = (Get-Date).ToString('s')
    total = $cases.Count
    pass = $pass
    warn = $warn
    fail = $fail
    results = $results
}

$report | ConvertTo-Json -Depth 30 | Set-Content -Encoding UTF8 $OutFile
Write-Host ""
Write-Host "Summary: PASS=$pass WARN=$warn FAIL=$fail TOTAL=$($cases.Count)" -ForegroundColor Cyan
Write-Host "Report saved to $OutFile" -ForegroundColor Cyan
